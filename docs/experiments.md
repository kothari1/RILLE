# Research workloads

| Question | Inputs to vary | Outputs to score |
| --- | --- | --- |
| Can a rover register local observations against coarser orbital products? | Map GSD, prior uncertainty, rover camera trajectory, scene and illumination | Localization error, valid match coverage and correct abstention |
| Which lighting and terrain conditions break stereo vision? | Sun elevation/azimuth, rock geometry, camera exposure, stereo baseline | Valid disparity, depth residual, shadow balanced accuracy and coverage |
| Which wheel and control design traverses a seam reliably? | Rover and wheel parameters, slope, speed and braking | Contact pass, travelled distance, chassis collision and terminal velocity |
| When does multi-rover parallelism help? | World count, independent vs shared scene, device and resets | Valid delivered transitions, P95, host memory, VRAM and cross-rover isolation |
| Where does sensor compute pay off? | Camera cadence, depth/RGB channels, resolution, ray generation and host transfer | Valid frames per eye and pairs, latency, dropped frames and timestamp agreement |
| How fast does a fixed learner reach a target? | Backend, batch sizes, seeds, learner schedule, held-out routes | Time to target, samples to target, held-out success and spread |
| Can a rover manipulate or traverse a rock? | Static vs activated loose body, rock geometry, mass, grip and terrain | Contact, pose, force, grasp, lift/release and disturbance. Requires a qualified manipulation profile. |

Keep training observations and evaluator state in separate outputs. Transfer claims about real lunar wheel dynamics require independent observations and a comparable contact and soil model.

## External evaluation

Compare planetary-task rollout scaling first against Space Robotics Bench. Evaluate terrain/deformation workflows against OmniLRS and same-camera shadow products against MARE. Published Sim2Dust policy curves and granular-media transfer provide a separate reference for learned mobility. Compare mission-system capabilities with NASA VIPER RSIM. Keep the task, hardware, time step, camera cadence, delivery boundary, reset, and accuracy criteria with every number. The currently measured speed ratio is RILLE CUDA against its paired CPU workload. [Space Robotics Bench](https://arxiv.org/abs/2509.23328) · [OmniLRS](https://arxiv.org/abs/2309.08997) · [MARE](https://arxiv.org/abs/2610.28465) · [Sim2Dust](https://arxiv.org/abs/2508.11503) · [NASA VIPER RSIM](https://ntrs.nasa.gov/api/citations/20240010930/downloads/viper-tech-2024-08-26.pdf)
