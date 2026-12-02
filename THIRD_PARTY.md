# Dependency notices

CyNPG's own files are MIT. No NPM implementation source was used.

| Dependency | License | Source / distribution notice |
|---|---|---|
| CyNNL v0.2 | MIT | External `CYNNL_DIR`; preserve its LICENSE |
| volk | MIT | Provided by CyNNL; preserve volk LICENSE.md |
| Vulkan-Headers | MIT OR Apache-2.0 | Provided by CyNNL; use the MIT option and preserve its notices |
| Slang compiler | MIT plus component notices | Build-time compiler, not linked by CyNPG; preserve bundled notices if redistributed |
| CyDoc 0.2.0 | MIT | Pinned official archive in `.CyDocBuild/vendor/`; distributed reader notices in `Documentation/DocData/assets/licenses/` |
| marked, Prism, esbuild | MIT | Documentation generation/highlighting/bundling; complete notices accompany the reader |

CPU-only CyNPG uses only CyNNL and the C++ standard library. The test/benchmark
Vulkan host uses the platform's installed Vulkan driver; the library itself
does not package or link a proprietary GPU runtime.
