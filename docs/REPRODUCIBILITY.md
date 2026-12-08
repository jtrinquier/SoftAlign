# Reproducibility

The revision registry binds each weight archive to its trusted original pickle checksum and source bundle checksum. Conversion verifies those checksums before reading trusted pickles; inference reads only NumPy arrays. `tools/import_models.py` is an offline conversion utility for trusted campaign bundles, not a loader for arbitrary downloaded pickles.

The structural encoder is the campaign ProteinMPNN encoder with three layers, 64 hidden/features, 64 neighbors, no inference coordinate noise and no dropout. Its source implementation is preserved under `softalign/validated`, with relative imports adapted for packaging. Tests compare the standalone encoder with the full pair model and check padding invariance. Geometry references and the hard-SW recurrence are copied from the audited campaign; the hard-SW sink requires two matched residues and is not a generic textbook SW definition.

Single-chain PDB inputs preserve insertion codes and return original residue IDs. Complete N/CA/C coordinates are required; CB is reconstructed with the historical convention. Inference uses sequential model residue indices, as the frozen external CATH protocol does. This convention should not be confused with an arbitrary multi-chain or missing-residue training input.

Paper training requires the frozen fold-disjoint lists, reference pair alignments, sampled update orders, optimizer schedule and selected validation checkpoint. Those datasets are not downloaded by the notebook. Recorded source protocols are included under `training/protocols`; they are provenance, not portable launch scripts. The training tutorial uses two public self-alignment examples, has no claim of fold generalization and does not replace the paper experiment. It demonstrates from-scratch initialization, deterministic seeds, coordinate noise only in training, and the same summed BCE formula in validation.

DS seed0 was used during protocol development. The registry records this role. Selecting model weights or hyperparameters using external CATH results is not permitted by this benchmark protocol.

All 49 checkpoint weights, including the five annealed-SW models, have been downloaded and converted. Every converted array was checked for exact equality against its original using NumPy 2.2.6. Conversion also supports NumPy 1.26 through a narrowly scoped array-reconstruction compatibility mapping, without changing global NumPy imports. See `model_import_validation.json`. `tools/fetch_models.sh` downloads metadata/weights only; no embeddings or all-pairs results.

Original upstream scripts/notebooks remain available in the cloned Git history. No upstream commits or pushes were made. Revisions are uncommitted local changes for review.

`softalign/search.py` now contains the unchanged audited DS scoring kernel and portable length-bucketed orchestration. Geometry executes in a scoped JAX float64 context; encoders and similarity products retain float32. The indexed pairwise historical lDDT is checked against the preserved dense reference, including repeated partners. Search ties preserve supplied target order. CPU and RTX 4090 validations are recorded separately from Jean Zay V100 measurements.
