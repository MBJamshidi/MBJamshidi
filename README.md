<div align="center">

<img src="./assets/banner.svg" alt="Mohammad (Behdad) Jamshidi, Digital Twin Tech Lead: digital twins, differentiable digital twins and physics-informed neural networks (PINNs). A physical asset streams sensor data into a 3D physics-informed digital twin, where an optimiser finds the optimum." width="100%" />

<br/>

<a href="https://scholar.google.com/citations?user=mtFk6hUAAAAJ&hl=en" title="Mohammad (Behdad) Jamshidi on Google Scholar"><img src="https://img.shields.io/badge/Google%20Scholar-4285F4?style=flat-square&logo=googlescholar&logoColor=white" alt="Google Scholar" /></a>
<a href="https://www.linkedin.com/in/mohammad-behdad-jamshidi-a0b45a71/" title="Mohammad (Behdad) Jamshidi on LinkedIn"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=flat-square&logo=linkedin&logoColor=white" alt="LinkedIn" /></a>
<a href="https://ieeexplore.ieee.org/author/37086283173" title="Mohammad (Behdad) Jamshidi on IEEE Xplore"><img src="https://img.shields.io/badge/IEEE%20Xplore-00629B?style=flat-square&logo=ieee&logoColor=white" alt="IEEE Xplore" /></a>
<a href="https://orcid.org/0000-0002-5312-6497" title="Mohammad (Behdad) Jamshidi on ORCID"><img src="https://img.shields.io/badge/ORCID-A6CE39?style=flat-square&logo=orcid&logoColor=white" alt="ORCID" /></a>
<a href="https://huggingface.co/MBJamshidi" title="Mohammad (Behdad) Jamshidi on Hugging Face"><img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face" /></a>

<br/>

### Mohammad (Behdad) Jamshidi

**I build digital twins that think: live models of real systems that combine physics, data and human expertise, and turn them into better decisions.**

<sub>Digital twins · Differentiable digital twins · Physics AI · Physics-informed neural networks (PINNs) · Human-informed neural networks (HINNs) · Inverse problems</sub>

</div>

> [!NOTE]
> **Currently** leading AI and digital twin development at **MetaMax**, and Postdoctoral Research Fellow at the College of Science, Technology, Engineering and Mathematics, **Murdoch University**.

## About

<img align="right" width="38%" src="./assets/timeline.svg" alt="Career timeline of Mohammad (Behdad) Jamshidi, from electrical and mechatronics engineering to digital twin leadership." />

I am **Mohammad (Behdad) Jamshidi**, an AI scientist and digital twin technologist, recognised by Stanford University among the top 2% of scientists worldwide and an IEEE Senior Member. My work brings together artificial intelligence, computer vision and signal processing to build twins that stay faithful to the physics of the systems they mirror.

I hold a PhD in Engineering and IT from the University of Technology Sydney. My path runs from electrical and mechatronics engineering, through industrial automation and IoT, to prognostics research between 2017 and 2021 on IGBTs, Li-ion batteries and electrolytic capacitors from aerospace programmes of NASA's Prognostics Center of Excellence.

In Europe I worked as an R&amp;D engineer at the Research and Innovation Centre for Electrical Engineering (RICE), University of West Bohemia, and as a Senior Technology Engineer at AbCheck. Today I lead digital twin work that reaches from bio-nano systems and medicine to energy infrastructure and smart buildings.

**Where I focus**

- **Digital twin platforms:** event-driven, cloud-agnostic architectures that connect sensors, models and decisions in real time.
- **Physics AI and physics-informed neural networks (PINNs):** models that respect governing equations, from transmission lines to tumour transport.
- **Differentiable digital twins and inverse problems:** twins that are differentiable end to end, so hidden parameters such as transport or retention rates can be recovered from measurements.
- **Human-informed neural networks (HINNs):** models that learn from experts and adapt how far they trust them.
- **Bio-nano IoT and medical AI:** twins of cells, tissue and devices inside the body.
- **Optimisation, agentic and edge intelligence:** federated and multi-agent systems that act close to the data.

## How I build digital twins

<img width="100%" src="./assets/twin-loop.svg" alt="The digital twin loop: sensors sense the asset, a physics-informed neural network models it, controllers optimise under physics constraints, and actuators and monitors act, with live data flowing between each step." width="100%" />

Every twin I lead follows one loop. Sensors stream the state of the real asset, a model that respects physics and expert knowledge turns that stream into understanding, an optimiser finds the best next move, and the outcome flows back so the twin keeps improving.

<p align="center"><img width="67%" src="./assets/twin-bridge.svg" alt="Bridge twin: sensors on the towers and mid-span stream strain, deflection and fatigue readings into the twin." /></p>

**The loop on a real structure.** Picture a suspension bridge. Strain gauges on the towers and at mid-span stream readings as traffic crosses, and a twin built on beam physics turns them into deflection and fatigue estimates the instruments cannot see directly. When the twin and the sensors start to disagree, that gap is the early warning. The optimiser then weighs inspection, load limits and repair timing, and each decision feeds back into the model.

> **Digital twin papers on structures and materials**
>
> - *Digital Twinning of a Magnetic Forging Holder to Enhance Productivity for Industry 4.0 and Metaverse.* *Processes* 11(6), 1703, 2023. [doi:10.3390/pr11061703](https://doi.org/10.3390/pr11061703)
> - *Metaverse and AI Digital Twinning of 42SiCr Steel Alloys.* *Mathematics* 11(1), 4, 2023. [doi:10.3390/math11010004](https://doi.org/10.3390/math11010004)

The same pattern carries from steel to cells. Only the physics and the sensors change.

<br clear="left"/>

## The science underneath: Physics AI

My models learn from three sources at once, and are trained to satisfy all three together.

```math
\min_{\theta}\; \underbrace{\mathcal{L}_{\text{data}}(\theta)}_{\text{measurements}}
\;+\; \lambda\, \underbrace{\big\lVert \partial_t u_\theta + \mathcal{N}[u_\theta] \big\rVert^2}_{\text{physics residual}}
\;+\; \mu\, \underbrace{\mathcal{L}_{\text{expert}}(\theta)}_{\text{human guidance}}
```

<p align="center"><img width="92%" src="./assets/pinn.svg" alt="A physics-informed neural network (PINN) with human-informed learning: inputs x and t flow to u, which is scored against data, physics and expert losses that are minimised together." /></p>

**Data** keeps the twin honest to what the sensors actually measure.

**Physics** penalises any prediction that breaks the governing equations, so the model stays credible where data is sparse.

**Expertise** brings in clinical or engineering judgement, weighted by how reliable it has proven. This is the idea behind my Human-Informed Neural Networks (HINNs).

> **Paper behind this idea**
>
> - *Human-Informed Neural Networks (HINNs): Trust-Adaptive Learning with Expert Guidance.* *Human-Centric Intelligent Systems*, 2026. [doi:10.1007/s44230-026-00173-2](https://doi.org/10.1007/s44230-026-00173-2)

Because the whole model is differentiable, the same training solves both forward problems (predict what the system will do) and inverse problems (infer the hidden parameters that explain what was measured). The result is a model that generalises beyond its training data and can explain itself in the language of the domain.

<br clear="left"/>

<p align="center"><img width="96%" src="./assets/twin-psyche.jpg" alt="Psychological digital twin concept: non-invasive EEG, heart rhythm, voice and self-report inform a separate human-guided computational model of mood, arousal and stress. Screening support, not diagnosis." /></p>

**When the system is a person.** A psychological digital twin follows mood, arousal and stress over time from voice, heart rhythm and self-report, and treats a clinician's judgement as one more trusted signal, which is exactly what human-informed neural networks are built for.

My open [speech emotion support](https://github.com/MBJamshidi/speech-emotion-support) tool pairs the Kessler K10 distress scale with voice recording for future vocal biomarker work. Twins like this support screening and earlier conversations about wellbeing. They do not diagnose.

> **Paper on speech emotion recognition**
>
> - *An octonion-based nonlinear echo state network for speech emotion recognition in Metaverse.* *Neural Networks* 163, 108–121, 2023. [doi:10.1016/j.neunet.2023.03.026](https://doi.org/10.1016/j.neunet.2023.03.026)

<br clear="right"/>

## Twins for medicine and biology

<img align="left" width="48%" src="./assets/twin-kidney.svg" alt="Kidney twin: sensors on the renal artery and cortex feed filtration rate, blood flow and clearance readings into the twin." />

My recent research builds **physics-informed digital twins for biology and medicine**, from bio-nano sensor networks inside the body to the transport of targeted polymers in breast tumours.

An organ twin such as this kidney couples filtration physics with patient measurements, so clinicians can ask how function changes with blood pressure, drugs or disease before they act. The physics fills the gaps where data is scarce, and human-informed learning lets clinical judgement guide the model without overriding the evidence.

> **Digital twin papers in medicine**
>
> - *Quantifying Macromolecular Transport and Retention Kinetics of Folate-Targeted Polymers in Breast Cancer: A Physics-Informed Differentiable Digital Twin Approach.* *ACS Omega* 11(49), 77389–77411, 2026. [doi:10.1021/acsomega.6c08392](https://doi.org/10.1021/acsomega.6c08392)
> - *Metaverse and Healthcare: Machine Learning-Enabled Digital Twins of Cancer.* *Bioengineering* 10(4), 455, 2023. [doi:10.3390/bioengineering10040455](https://doi.org/10.3390/bioengineering10040455)
> - *Metaverse and Medical Diagnosis: A Blockchain-Based Digital Twinning Approach Based on MobileNetV2 Algorithm for Cervical Vertebral Maturation.* *Diagnostics* 13(8), 1485, 2023. [doi:10.3390/diagnostics13081485](https://doi.org/10.3390/diagnostics13081485)
> - *Cancer Digital Twins in Metaverse.* *20th International Conference on Mechatronics – Mechatronika (ME)*, IEEE, 2022. [doi:10.1109/ME54704.2022.9983328](https://doi.org/10.1109/ME54704.2022.9983328)

<br clear="left"/>

<p align="center"><img width="75%" src="./assets/twin-brain.png" alt="Conceptual brain digital twin: a folded anatomical brain with a thin cortical electrode grid and flat ribbon connector beside a separate translucent blue brain mesh." /></p>

**A brain digital twin concept.** Cortical electrode signals could inform a computational model of hidden neural activity. This is a research illustration, not a validated diagnostic or treatment device. [Explore the brain twin concept](https://mbjamshidi.github.io/twins/brain/).

<div align="center">

<img width="100%" src="./assets/twin-vpp.svg" alt="Virtual power plant digital twin: solar arrays, a power transformer, battery storage, a wind turbine and homes coordinated as a smart grid, with live PV generation, battery state of charge and transformer loading." />

</div>

**From organs to the grid.** The same physics-informed thinking runs a virtual power plant. Rooftop and utility solar, battery storage, wind and the substation transformer are modelled as one twin, so the operator sees generation, storage and transformer loading together and can dispatch them like a single plant.

The twin respects the power balance and frequency dynamics of the grid, forecasts solar and demand, and flags a transformer running hot before it ages. My earlier work on power cable and transmission line PINNs is the physics layer underneath.

> **Papers behind this twin**
>
> - *A Physics-Informed Neural Network Framework for Lossy Telegrapher Equations with a Formulated Multi-Physics Environmental Extension.* *Computation* 14(9), 208, 2026. [doi:10.3390/computation14090208](https://doi.org/10.3390/computation14090208) · Code: [TwinLinePINN](https://github.com/MBJamshidi/TwinLinePINN)
> - *An intelligent digital twinning approach for complex circuits.* *Applied Soft Computing* 154, 111327, 2024. [doi:10.1016/j.asoc.2024.111327](https://doi.org/10.1016/j.asoc.2024.111327)



<img align="right" width="48%" src="./assets/twin-lungs.svg" alt="Lung twin: airway sensors feed tidal volume, airway pressure and gas exchange readings into the twin." />

**Breathing as a dynamic system.** A respiratory twin links pressure, volume and flow through the mechanics of the airways and lung tissue. Ventilator settings and treatment options can be explored on the twin first, and every new breath recorded at the bedside sharpens it.

These twins rely on the same three-part learning shown above: measured signals, the governing physics and expert guidance, trained together.

<br clear="right"/>

## Recognition

<img src="./assets/impact.svg" alt="Research impact of Mohammad (Behdad) Jamshidi: 80+ peer-reviewed publications, 3,000+ citations, Stanford/Elsevier Top 2% scientists list, IEEE Senior Member." width="100%" />

- Named among the **top 2% of scientists** worldwide by Stanford University in 2022, 2023, 2024 and 2025
- **IEEE Senior Member** since 2023, and Chair of the IEEE Student Branch at UTS since 2023
- **80+ papers**, including Highly Cited and Hot Papers in Web of Science, with **3,000+ citations**, two book chapters and five granted patents
- Seven times among the **top 10 most popular papers in IEEE Xplore** during 2020 and 2021
- Selected for **CSIRO ON Prime** in 2024, building decentralised computing and deep learning frameworks for biotechnology
- **Best Presenter Award**, IEEE UEMCON 2021 in New York, and **Best Paper Award**, 3rd International Conference on Knowledge Engineering, 2016

<details>
<summary><b>Peer review and service</b></summary>
<br/>

Reviewer for *Philosophical Transactions A* of the Royal Society since 2022, and for IEEE Transactions on Industrial Informatics, IEEE Wireless Communications, IEEE Access, IEEE Open Journal of the Computer Society, IEEE Open Journal of Engineering in Medicine and Biology, Applied Soft Computing, Artificial Intelligence Review, Journal of Energy Storage and the International Journal of Computer Vision. Technical committee member for IEEE conferences.

</details>

## Bacteria and bio-nano twins

<img align="right" width="48%" src="./assets/twin-bacteria.svg" alt="Bacteria twin: microscopy feeds growth, motility and species readings into the twin." />

**Living cells as a system.** A bacteria twin reads growth, motility and species from microscopy, and couples them with the kinetics of the culture, so a bioprocess can be steered before it drifts. Bio-nano sensor networks (IoBNT) carry those readings from inside the process to the twin.

My open microscopy dataset of 2,033 images across 33 bacteria species supports this line of work. My full publication list is on [Google Scholar](https://scholar.google.com/citations?user=mtFk6hUAAAAJ&hl=en) and [ORCID](https://orcid.org/0000-0002-5312-6497).

> **Digital twin papers in biology and bio-nano systems**
>
> - *Edge IoBNT Networks for Bioprocess Digital Twins: A Physics-Informed ML Approach.* *IEEE Wireless Communications and Networking Conference (WCNC)*, 2026. [doi:10.1109/WCNC65185.2026.11555239](https://doi.org/10.1109/WCNC65185.2026.11555239)
> - *Physics-Informed Neural Networks for Bio-Nano Digital Twins: A Multimodel Framework With IoBNT Integration.* *IEEE Internet of Things Journal* 12(24), 53868–53884, 2025. [doi:10.1109/JIOT.2025.3621421](https://doi.org/10.1109/JIOT.2025.3621421)
> - *Revolutionizing biological digital twins: Integrating internet of bio-nano things, convolutional neural networks, and federated learning.* *Computers in Biology and Medicine* 189, 109970, 2025. [doi:10.1016/j.compbiomed.2025.109970](https://doi.org/10.1016/j.compbiomed.2025.109970)
> - *Integrating IoBNT and AI-Enabled Digital Twins in E-Health and Biotechnology.* *IEEE Globecom Workshops*, 1286–1291, 2025. [doi:10.1109/GCWKSHPS68340.2025.11590963](https://doi.org/10.1109/GCWKSHPS68340.2025.11590963)
> - *Federated and Physics-Informed AI Models for Real-Time Bio-Nano Digital Twins Using IoBNT.* PhD thesis, University of Technology Sydney, 2025.
> - *CNN-FL for Biotechnology Industry Empowered by Internet-of-BioNano Things and Digital Twins.* *IEEE Internet of Things Magazine* 7(5), 54–63, 2024. [doi:10.1109/IOTM.001.2400081](https://doi.org/10.1109/IOTM.001.2400081)
> - *Metaverse and microorganism digital twins: A deep transfer learning approach.* *Applied Soft Computing* 147, 110798, 2023. [doi:10.1016/j.asoc.2023.110798](https://doi.org/10.1016/j.asoc.2023.110798)

<br clear="right"/>

## Engineering standards

<img src="./assets/standards.svg" alt="Physics-consistent, data-validated, expert-guided, peer-reviewed, edge-ready." width="100%" />

<p align="center"><img width="96%" src="./assets/twin-ev.svg" alt="Electric vehicle twin: battery and wheel sensors feed state of charge, cell temperature and remaining useful life into the twin." /></p>

**Prognostics you can trust on the road.** My path into twins began with prognostics: between 2017 and 2021 I analysed IGBTs, Li-ion batteries and electrolytic capacitors from aerospace programmes of NASA's Prognostics Center of Excellence, and modelled Li-ion behaviour with adaptive neuro-fuzzy systems.

An electric vehicle twin applies the same ideas while the car is driving. It estimates state of charge, cell temperature and remaining useful life from live signals, runs at the edge inside the vehicle, and stays consistent with battery physics.

> **Digital twin papers on electric drives and vehicles**
>
> - *Digital Twin Model of Electric Drives Empowered by EKF.* *Sensors* 23(4), 2006, 2023. [doi:10.3390/s23042006](https://doi.org/10.3390/s23042006)
> - *A Digital Twinning Approach for the Internet of Unmanned Electric Vehicles (IoUEVs) in the Metaverse.* *Electronics* 12(9), 2016, 2023. [doi:10.3390/electronics12092016](https://doi.org/10.3390/electronics12092016)
> - *EKF Digital Twinning of Induction Motor Drives for the Metaverse.* *20th International Conference on Mechatronics – Mechatronika (ME)*, IEEE, 2022. [doi:10.1109/ME54704.2022.9983341](https://doi.org/10.1109/ME54704.2022.9983341)

<br clear="left"/>

<p align="center"><img width="96%" src="./assets/twin-robotics.svg" alt="Robotics digital twin: an industrial robot arm, a humanoid robot and magnetic micro-robots in a lab-on-chip, with live joint torque, gait balance and micro-swarm tracking." /></p>

**Machines that move, at every scale.** The same loop runs robots from the factory floor down to the micro scale. For an industrial arm, the twin solves the arm's rigid-body dynamics to predict joint torque and spot wear before it becomes a fault. For a humanoid, it tracks balance as the robot walks and reaches.

At the micro scale, the twin steers a swarm of magnetic micro-robots through a lab-on-chip, close to the bio-nano world of my capsule and IoBNT research. Physics keeps each twin honest about what the machine can really do.

> **Digital twin paper in robotics**
>
> - *Digital Twin of a Magnetic Medical Microrobot with Stochastic Model Predictive Controller Boosted by Machine Learning in Cyber-Physical Healthcare Systems.* *Information* 13(7), 321, 2022. [doi:10.3390/info13070321](https://doi.org/10.3390/info13070321)

<br clear="right"/>

## Open source and datasets

<p align="center"><img width="62%" src="./assets/twin-building.svg" alt="Smart building twin: sensors feed energy use, occupancy and HVAC load into the twin." /></p>

**Buildings that run themselves.** My open [building agents demo](https://github.com/MBJamshidi/Building-Agents-Demo) shows three working agents that monitor and operate a building, and my [smart-home monitoring dataset](https://github.com/MBJamshidi/HomeMonitoringSystemDataSet) gives researchers real sensor data to start from. Together they sketch a building twin that tracks energy, occupancy and HVAC load, and acts on them.

Below is a selection of my public code, data and teaching material.

<br clear="right"/>

| Project | What it does | Stack |
|---|---|---|
| [Human-Informed Neural Networks (HINN)](https://github.com/MBJamshidi/Human-Informed-Neural-Networks-HINN) | Trust-adaptive learning with expert guidance | Python |
| [PINNs for transmission lines](https://github.com/MBJamshidi/Physics-Informed-Neural-Networks-Transmission-lines) | Thermal dynamics of power cables and transmission lines | Python |
| [Building agents demo](https://github.com/MBJamshidi/Building-Agents-Demo) | Three working agents that monitor and operate a building | Python |
| [Speech emotion support](https://github.com/MBJamshidi/speech-emotion-support) | Non-diagnostic screening that pairs the Kessler K10 scale with voice recording for future vocal biomarker work | Python |
| [ANFIS battery modelling](https://github.com/MBJamshidi/Black-Box-Modeling-Using-Adaptive-Neuro-Fuzzy-Inference-System) | Nonlinear system identification of a Li-ion battery | ANFIS |
| [PINN basics](https://github.com/MBJamshidi/physics-informed-neural-networks-basics) | A starting point for physics-informed neural networks | Python |

**Open datasets:** [Bacteria microscopy, 2,033 images across 33 species](https://github.com/MBJamshidi/Bacteria-2033Images-33Types-dataset) · [Smart-home monitoring sensor data](https://github.com/MBJamshidi/HomeMonitoringSystemDataSet)

**Teaching:** a [Python basics series](https://github.com/MBJamshidi?tab=repositories&q=PythonBasics) of short Jupyter notebooks on data handling with pandas and NumPy.

## Tools I work with

<p>
<img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
<img src="https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white" alt="Keras" />
<img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
<img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy" />
<img src="https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white" alt="pandas" />
<img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter" />
<img src="https://img.shields.io/badge/MATLAB-0076A8?style=flat-square&logo=mathworks&logoColor=white" alt="MATLAB" />
<img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face" />
<img src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker" />
<img src="https://img.shields.io/badge/GitHub%20Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white" alt="GitHub Actions" />
</p>

## Let's connect

I'm glad to talk about digital twins, physics-informed or human-informed AI, and research or industry collaborations. The quickest way to reach me is [LinkedIn](https://www.linkedin.com/in/mohammad-behdad-jamshidi-a0b45a71/).

<p align="center"><sub>Mohammad (Behdad) Jamshidi · Digital Twin Tech Lead · Digital twins, differentiable digital twins, Physics AI, physics-informed and human-informed neural networks, inverse problems</sub></p>

<img src="./assets/footer.svg" alt="Physics, data and people, in one living model." width="100%" />
