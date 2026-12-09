# Changelog

## Unreleased (0.4.0)

Breaking change for 0.3.0 users: update every SDK import to start with
`recoleva`, including submodule imports and dotted paths in configuration.
For example, use `from recoleva import MemoryClient`. The previous import
namespace is removed. The public API version is now 3. Client behavior and storage contracts are unchanged.

## 0.3.0

Initial standalone Recoleva release, with API v2.
Includes cognitive/procedural memory, typed host adapters, storage composition,
portable/PostgreSQL contracts and lifecycle/recovery/upgrade examples.
General evaluation is separate. Scripted proof does not establish model quality.
