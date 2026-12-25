# Checkpoints and repository layout

## Model files

`pepf3-import SOURCE DESTINATION.model` checks the MessagePack envelope and copies the original bytes. It refuses a pre-existing destination. Use `pepf3-inspect DESTINATION.model --short` to check whether the architecture is available. Run an energy and force comparison before replacing a working simulation. Keep the original files.

Training writes `initial_model.model`, `latest_model.model`, periodic snapshots, best models and final models. Stage and epoch qualifiers depend on the configuration. A training restart also needs its original configuration and optimizer state in `restart_checkpoint.pkl`. An imported model alone provides weights. Existing serialized Python restart objects may refer to the previous package namespace. Resume old runs in their original environment unless you have separately validated those objects. Only open trusted datasets, checkpoints and plugins.

For a weight-only start from a compatible model, use the training command's `--model_file` option. Set `PEPF3_DEVICE` for CLI device selection and `PEPF3_MODULES_PATH` for additional trusted modules. MD accepts YAML and legacy text inputs. Paths inside MD files are resolved from the working directory.

## Source layout

| Path | Contents |
| --- | --- |
| `src/pepf3/models/potential.py` | Model construction, derivatives, serialization |
| `src/pepf3/models/embeddings/percet.py` | PERCET short-range messages and long-range descriptors |
| `src/pepf3/models/physics/` | Physical terms including two packaged reference tables |
| `src/pepf3/training/` | Dataset loaders, optimizers, fidelity setup, training and resume |
| `src/pepf3/md/` | Integration, thermostats, neighbor updates and parallel execution |
| `src/pepf3/ase.py` | ASE calculator |
| `src/pepf3/experimental/` | Optional GPU inference code inherited from the research branch |
| `examples/` | Training preset, inference script and MD smoke test |
| `tests/` | Regression tests, generated model fixture and small input geometries |

## Before publishing

Review `git ls-files` and `git status --ignored`. Git ignores local models, datasets, run directories, caches and trajectories. The source distribution includes a compressed numeric D3 table and the NLH coefficients used at runtime. Only the small test and example geometries are allowlisted. Build a source snapshot with `git archive --format=zip -o dist/pepf3-source.zip HEAD` after creating the dist directory. Avoid archiving the entire working directory, which may contain private data.
