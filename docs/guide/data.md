# Data

All data is tracked in `data/`.

## Raw data

`data/raw/patient_0N.vtu` are the patient meshes as delivered: triangular surface meshes with the
cell data `fibers` (one fiber vector per triangle) and `anatomical_tags`. They are the input of the
mesh downsampling and of the angle field
({mod}`bayes_cep.preprocessing.mesh_downsampling`, {mod}`bayes_cep.preprocessing.angle_field`).

## Preprocessed patients

`data/preprocessed/patient_0N/` holds everything an inference needs for one patient. The *coarse*
mesh is the one the inference runs on, the *fine* mesh defines the pacing site.

| File | Contents |
| --- | --- |
| `mesh_coarse.vtu`, `mesh_fine.vtu` | triangular surface meshes of the two resolutions |
| `basis_coarse.npy`, `basis_fine.npy` | local tangent-plane basis vectors per simplex, shape `(num_simplices, 3, 2)`; a fiber angle is measured against them |
| `raw_angles_fine.npy` | the fiber angle per vertex of the fine mesh, as computed from the raw fibers |
| `smoothed_angles_coarse.npy`, `smoothed_angles_fine.npy` | the same after axial smoothing, which is the observed field of the moment fit |
| `synthetic_angles_coarse.npy` (+ `.json`) | the synthetic ground truth: a sample of the zero-mean prior of the angle, wrapped onto (-π/2, π/2], per vertex; like a patient field, the angle alone (patient 1 only) |
| `synthetic_prior_mean_angles_coarse.npy` | the constant prior mean orientation for the synthetic ground truth, -10° (in radians) per vertex, as `notebooks/prior_calibration.ipynb` finds it; the `prior_mean_path` of a preprocessing run |
| `uac_submesh_data_coarse.npz`, `uac_construction.log` | the universal coordinates (`uac-py`) used to map fields between patients |

`data/preprocessed/mapped_to_patient_01/` holds the angle and fiber fields of the other patients
transferred to patient 1 (`angles_from_patient_0N.npy`, `fibers_from_patient_0N.npy`) and their
axial mean (`mean_angles.npy`).

## The output of a preprocessing run

The inference runs read exactly the files of `PreprocessedData`
(`runs.shared.preprocessed_data.PreprocessedData`), which a preprocessing run writes into
its `results` directory:

| File | Contents |
| --- | --- |
| `ground_truth_angle_field.npy` | the ground truth angle per vertex [rad] |
| `prior_mean_angle_field.npy` | the prior mean [rad] per vertex: zero, or a constant from a prior mean run; never derived from the ground truth |
| `initial_site_vertex_indices.npy` | the vertices of the initial sites; the inference has to use the same |
| `observed_site_indices.npy` | for every observation the position of its site in the list above |
| `observed_vertex_indices.npy` | the observed vertices |
| `observed_activation_times.npy` | the noisy activation times at those vertices |
| `observation_noise_variance.npy` | the noise variance, which the likelihood of the inference reuses |

The preprocessing run is the only place where data is generated: it solves the eikonal equation for
the ground truth from every initial site, draws the observed vertices, distributes them over the
sites and adds the noise
({mod}`bayes_cep.preprocessing.synthetic_observations`). The notebooks `data_preprocessing`,
`uac_transfer` and `synthetic_ground_truth` produce the files above the runs.
Each saves a record next to its files (`preprocessing_provenance.json`, `uac_provenance.json`,
`fiber_transfer_provenance.json`, the record of the ground truth): the settings, the hashes of the
inputs and outputs and the code state. `data_preprocessing` and `uac_transfer` can load their
saved results instead of recomputing them (`LOAD_SAVED_RESULT`) and then compare the record with the
current settings.
