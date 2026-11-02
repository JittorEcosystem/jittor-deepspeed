# Repository rules

- Own only DeepSpeed-private integration. General tensor/device capabilities belong in Jittor; public Torch semantics belong in jittor-compat.
- Synchronize the target remote branch before edits and preserve local work. Source, version and rollback guards must remain fail-closed.
- Host tests use controlled fake framework/library modules and real compat mechanisms. They do not establish numerical, device or training support.
- Run real tensor tests separately with an activated Jittor frontend; record the actual device and avoid CPU fallback claims.
- Run host contracts and wheel/sdist checks before committing. Keep logs, environments, model data and build artifacts outside this checkout.
- Keep Chinese and English documentation paired. Preserve original licenses, fixture attribution and version/source identities.
- Stage only task files. Publish or push only when requested.

- `docs/support*.md` and `docs/validation*.md` are generated together by `tools/support_matrix.py`; never edit statuses, anchors or report sections manually. Keep one task row, four device links and the fixed validation format. Update scope/evidence and bilingual task names instead.
