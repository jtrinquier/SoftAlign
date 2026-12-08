import io,json,tarfile,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch
import numpy as np
from softalign.foldseek_client import FoldseekClient,FoldseekError,read_results
from softalign.structures import load_structure
from softalign.decoding import decode,native_sw
from softalign.validated.hard_sw_reference import decode_reference
ROOT=Path(__file__).resolve().parents[1]

class API(unittest.TestCase):
 def test_failed_ticket_stops(self):
  c=FoldseekClient(session=Mock());c._json=Mock(return_value={'status':'ERROR'})
  with self.assertRaises(FoldseekError):c.wait_for_job('x',interval=.001,max_wait=.01)
 def test_unknown_status_stops(self):
  c=FoldseekClient(session=Mock());c._json=Mock(return_value={'status':'SURPRISE'})
  with self.assertRaises(FoldseekError):c.wait_for_job('x')
 def test_timeout(self):
  c=FoldseekClient(session=Mock());c._json=Mock(return_value={'status':'PENDING'})
  with self.assertRaises(TimeoutError):c.wait_for_job('x',interval=.001,max_wait=.002)
 def test_chain_selection(self):
  line='ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C'
  other=line[:21]+'B'+line[22:]
  with self.assertRaises(ValueError):FoldseekClient._extract_atom_records(line+'\n'+other)
  result=FoldseekClient._extract_atom_records(line+'\n'+other,'B');self.assertNotIn('ALA A',result);self.assertIn('ALA B',result)
 def test_archive_schema_and_empty(self):
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'result.tar.gz'
   row=['q','AF-P1-F1-model_v6','100','2','0','0','1','2','1','2','1','0','10','2','2','AA','AA','0,0,0,1,1,1','AA']
   for text,expected in [('\t'.join(row)+'\n',1),('',0)]:
    with tarfile.open(path,'w:gz') as t:
     data=text.encode();info=tarfile.TarInfo('../../outside.m8');info.size=len(data);t.addfile(info,io.BytesIO(data))
    self.assertEqual(len(read_results(path)),expected)
   self.assertFalse((Path(d).parent/'outside.m8').exists())
 def test_bad_schema_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'x.tar'
   with tarfile.open(path,'w') as t:
    data=b'q\tt\n';info=tarfile.TarInfo('x.m8');info.size=len(data);t.addfile(info,io.BytesIO(data))
   with self.assertRaises(FoldseekError):read_results(path)

class Numerical(unittest.TestCase):
 def test_indexed_geometry_matches_dense(self):
  from softalign.validated.metric_checks import legacy_lddt,indexed_legacy_lddt
  rng=np.random.default_rng(7)
  for n,m in [(9,13),(20,7)]:
   q=rng.normal(size=(n,3))*5;t=rng.normal(size=(m,3))*5
   for qi,ti in [(np.arange(n),rng.integers(m,size=n)),(np.array([],int),np.array([],int)),(np.arange(min(n,m)),np.arange(min(n,m)))]:
    matrix=np.zeros((n,m));matrix[qi,ti]=1
    self.assertAlmostEqual(indexed_legacy_lddt(q,t,qi,ti),legacy_lddt(q,t,matrix),places=8)

 def test_batched_search_and_cache(self):
  from softalign.inference import Aligner
  from softalign.search import SearchDatabase
  q=load_structure(ROOT/'examples/1CRN.pdb');t=load_structure(ROOT/'examples/1UBQ.pdb');a=Aligner()
  targets=[('z',ROOT/'examples/1UBQ.pdb'),('a',ROOT/'examples/1UBQ.pdb'),('self',ROOT/'examples/1CRN.pdb')]
  with tempfile.TemporaryDirectory() as d:
   cache=Path(d)/'embeddings.sqlite'
   db=SearchDatabase(targets,a,cache)
   self.assertEqual(db.cache_hits,1);self.assertEqual(db.cache_misses,2)
   rows,failures=db.search(q,exclude=['self'],cell_budget=100000)
   self.assertFalse(failures);self.assertEqual([r['target'] for r in rows],['z','a'])
   reference=a.compare(q,t)
   for metric in ['historical_lddt','ca_lddt','aligned_pairs']:
    self.assertAlmostEqual(rows[0][metric],reference[metric],places=6)
   with patch.object(a,'encode',side_effect=AssertionError('Cached target re-encoded')):
    reused=SearchDatabase(targets,a,cache)
    self.assertEqual(reused.cache_hits,3);self.assertEqual(reused.cache_misses,0)
   sw,_=db.search(q,mode='rescued_sw',exclude=['self'])
   reference=a.compare(q,t,'rescued_sw')
   self.assertAlmostEqual(sw[0]['historical_lddt'],reference['historical_lddt'],places=8)

 def test_batched_correspondences_padding_and_ties(self):
  import jax,jax.numpy as jnp
  from softalign.search import evaluate,neighbors
  rng=np.random.default_rng(18)
  eq=rng.normal(size=(100,64)).astype(np.float32)
  et=rng.normal(size=(3,100,64)).astype(np.float32)
  eq[:2]=0;et[0,:2]=0  # Explicit dot-product ties and padded target tails.
  query=rng.normal(size=(37,3));target=rng.normal(size=(3,100,3))
  lengths=np.array([53,72,19],np.int32)
  with jax.experimental.enable_x64():
   _,maps=jax.device_get(evaluate(jnp.asarray(eq),jnp.asarray(et),jnp.asarray(target),np.int32(37),lengths,*map(jnp.asarray,neighbors(query))))
  for j,m in enumerate(lengths):
   sim=np.asarray(jnp.dot(jnp.asarray(eq[:37]),jnp.asarray(et[j,:m]).T,precision=jax.lax.Precision.HIGHEST))
   pairs=decode(sim)
   expected=np.full(100,-1,int);expected[pairs[:,0]]=pairs[:,1]
   np.testing.assert_array_equal(maps[j],expected)

 def test_plm_batched_search(self):
  from softalign.inference import Aligner
  from softalign.search import SearchDatabase
  q=load_structure(ROOT/'examples/1CRN.pdb');t=load_structure(ROOT/'examples/1UBQ.pdb')
  a=Aligner('esm2_ds64_main_seed0');rng=np.random.default_rng(9)
  x=rng.normal(size=(len(q.xyz),1280)).astype(np.float32);y=rng.normal(size=(len(t.xyz),1280)).astype(np.float32)
  db=SearchDatabase([('t',ROOT/'examples/1UBQ.pdb')],a,target_embeddings={'t':y})
  rows,bad=db.search(q,query_features=x)
  self.assertFalse(bad)
  reference=a.compare(q,t,query_embedding=a.project_embeddings(x),target_embedding=a.project_embeddings(y))
  self.assertAlmostEqual(rows[0]['historical_lddt'],reference['historical_lddt'],places=6)

 def test_parser_backbone(self):
  q=load_structure(ROOT/'examples/1CRN.pdb');self.assertEqual(q.xyz.shape,(46,4,3));self.assertEqual(len(q.sequence),46)
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'missing.pdb';p.write_text('\n'.join(l for l in (ROOT/'examples/1CRN.pdb').read_text().splitlines() if l[12:16].strip()!='N'))
   with self.assertRaises(ValueError):load_structure(p)
 def test_hard_sw_reference(self):
  for shape in [(2,2),(7,9),(9,7)]:
   for matrix in [np.zeros(shape),np.random.default_rng(13).normal(size=shape)]:
    a,p=native_sw()(matrix,-1.,-3.);b,q=decode_reference(matrix,-1.,-3.)
    self.assertAlmostEqual(a,b,places=10);np.testing.assert_array_equal(p,q)
 def test_reciprocal_many_to_one(self):
  a=np.array([[3,0],[2,1],[0,4]])
  np.testing.assert_array_equal(decode(a),[[0,0],[2,1]])
  self.assertEqual(len(decode(a,'row')),3);self.assertEqual(len(decode(a,'column')),2)
 def test_model_and_encoder(self):
  from softalign.inference import Aligner,registry,load_model,ENCODER,structure_inputs
  q=load_structure(ROOT/'examples/1CRN.pdb');a=Aligner();x=a.encode(q)
  result=a.compare(q,q,query_embedding=x,target_embedding=x)
  self.assertAlmostEqual(result['historical_lddt'],1.);self.assertAlmostEqual(result['ca_lddt'],1.)
  # The dense pair model and exported encoder must agree on valid similarities.
  import jax,haiku as hk
  from softalign.validated.END_TO_END_MODELS import END_TO_END
  def full(u,v,l):return END_TO_END(64,64,64,3,64,augment_eps=0.,dropout=0.,affine=True,soft_max=True)(u,v,l,1.)
  u=structure_inputs(q);_,sim,_=hk.transform(full).apply(a.params,a.key,u,u,np.array([[46,46]],np.int32))
  np.testing.assert_allclose(x@x.T,np.asarray(sim)[0,:46,:46],rtol=2e-5,atol=2e-5)
  np.testing.assert_allclose(x,np.asarray(ENCODER(a.params,a.key,structure_inputs(q,600)))[0,:46],rtol=1e-4,atol=1e-4)
  _,catalog=registry()
  for name,card in catalog.items():
   params,_=load_model(name)
   self.assertTrue(all(np.isfinite(v).all() for module in params.values() for v in module.values()))
  plm=Aligner('esm2_ds64_main_seed0');z=plm.project_embeddings(np.ones((3,1280),np.float32));self.assertEqual(z.shape,(3,64))

if __name__=='__main__':unittest.main()
