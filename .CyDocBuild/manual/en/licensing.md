---
id: licensing
title: Licensing and redistribution
description: Keep the library and documentation dependency notices.
section: Manual
order: 9
parent: overview
revision: 1
---

## Library license {#license}

CyNPG uses the MIT license. CyNNL remains an external MIT dependency and supplies the neural implementation. Keep applicable copyright and permission notices when redistributing source or compiled components.

| Component | Terms | Scope |
|---|---|---|
| CyNPG | MIT | C++/Slang guiding and benchmark |
| CyNNL v0.2 | MIT | Neural encoding, inference, training and EMA |
| volk | MIT | Optional Vulkan loader |
| Vulkan-Headers | MIT OR Apache-2.0 | Optional Vulkan headers; MIT option available |
| Slang | MIT and component notices | Build-time compiler, not linked by CyNPG |
| CyDoc 0.2.0 | MIT | Documentation generation and distributed reader |
| marked, Prism, esbuild | MIT | Documentation compilation/highlighting/bundling |

The reader's notices are distributed under `DocData/assets/licenses/`. This table is an index, not a replacement for their complete texts. The C++ library runtime does not need Node.js or CyDoc.

## References {#references}

The independent mathematical implementation follows [Neural Parametric Mixtures for Path Guiding](https://neuropara.github.io/) by Dong, Wang and Li, and [stable vMF sampling](https://www.mitsuba-renderer.org/~wenzel/files/vmf.pdf) described by Jakob.

The source repository is [MrMybal/CyNPG](https://github.com/MrMybal/CyNPG), the neural dependency is [MrMybal/CyNNL](https://github.com/MrMybal/CyNNL), and documentation tooling is [MrMybal/CyDoc](https://github.com/MrMybal/CyDoc). Use the repository issue tracker for software problems; a source distribution does not establish a stable/alpha/beta designation.
