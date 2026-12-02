# Documentation toolchain

This workspace uses the official **CyDoc 0.2.0** archive under `vendor/`.
It is the same versioned package used by CyNNL; no registry package of the
same name is substituted. Node.js 22+ is required only for generation.

```sh
npm ci
npm run build
npm run check
```

Both commands regenerate `../Documentation/`. Edit the complete English pages
in `manual/en/`, then their French translations in `manual/fr/`, keeping page
IDs, explicit anchors and revisions aligned. Never patch generated bundles.
Distribute the whole `Documentation/` directory; it opens through
`Documentation.html` without Node.js, a server or a network connection.

Keep private generation records in the ignored `internal/` directory, outside
the manual roots. The library's CMake build does not depend on this workspace.
