"""Small executable training tutorial; NOT the frozen paper training protocol."""
from pathlib import Path
import csv,json
import haiku as hk
import jax
import jax.numpy as jnp
from jax.example_libraries.optimizers import adam
import numpy as np
from .inference import structure_inputs
from .validated.END_TO_END_MODELS import END_TO_END


def run_demo(train_structure,validation_structure,output,updates=2,learning_rate=1e-3,seed=0):
    if updates<1 or learning_rate<=0:raise ValueError('Positive updates and learning rate required')
    if train_structure.sequence==validation_structure.sequence:raise ValueError('Use different structures for this tutorial train/validation example')
    jax.config.update('jax_enable_x64',False);jax.config.update('jax_threefry_partitionable',False)
    def forward(x,y,lengths,augmentation):
        return END_TO_END(64,64,64,num_encoder_layers=3,k_neighbors=64,augment_eps=augmentation,dropout=0.,affine=True,soft_max=True)(x,y,lengths,1.)[0]
    train=hk.transform(lambda x,y,lens:forward(x,y,lens,.05))
    validation=hk.transform(lambda x,y,lens:forward(x,y,lens,0.))
    def inputs(s):
        n=len(s.xyz);return structure_inputs(s,size=n),jnp.array([[n,n]],jnp.int32)
    x,lens=inputs(train_structure);v,vlens=inputs(validation_structure)
    def bce(pred):
        truth=jnp.eye(pred.shape[1])[None]
        return (-truth*jnp.log(pred+1e-4)-(1-truth)*jnp.log(1-pred+1e-4)).sum((1,2)).mean()
    # Both losses are sums over residue pairs, averaged over examples.
    def loss(params,key):return bce(train.apply(params,key,x,x,lens))
    evaluate=jax.jit(lambda params:bce(validation.apply(params,jax.random.PRNGKey(0),v,v,vlens)))
    init,update,get=adam(learning_rate);params=train.init(jax.random.PRNGKey(seed),x,x,lens);state=init(params)
    @jax.jit
    def step(state,index):
        loss_value,g=jax.value_and_grad(loss)(get(state),jax.random.fold_in(jax.random.PRNGKey(seed+1000),index))
        return update(index,g,state),loss_value
    history=[dict(update=0,train_bce=None,validation_bce=float(evaluate(params)))];best=(history[0]['validation_bce'],params,0)
    for i in range(updates):
        state,value=step(state,jnp.int32(i));params=get(state);score=float(evaluate(params))
        if not np.isfinite([float(value),score]).all():raise RuntimeError('Nonfinite training/validation loss')
        history.append(dict(update=i+1,train_bce=float(value),validation_bce=score))
        if score<best[0]:best=(score,params,i+1)
        print(history[-1],flush=True)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    with (output/'learning_curve.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=history[0]);writer.writeheader();writer.writerows(history)
    flat={};layout={}
    for module,values in best[1].items():
        for variable,value in values.items():key=f'p{len(flat):04d}';flat[key]=np.asarray(value);layout[key]=[module,variable]
    np.savez_compressed(output/'demo_best.npz',**flat)
    (output/'demo.json').write_text(json.dumps(dict(tutorial_only=True,task='self alignment of two separate public structures',
        paper_reproduction=False,updates=updates,learning_rate=learning_rate,seed=seed,best_update=best[2],layout=layout,
        note='No fold-generalization claim; use the frozen training protocol and real pair labels for scientific training.'),indent=2)+'\n')
    return history
