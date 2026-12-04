---
name: github-release-backup
description: Move large checkpoint or DVC backups to GitHub Releases, benchmark transfer speed, and resume interrupted uploads from verified assets. Use for release asset backup and restore, including post-reboot recovery.
---

# GitHub Release backup

## Inventory and reconcile

- Resolve the source store, repository, release visibility and backup scope from the request and repo record. Keep the same draft on resume. Freeze source paths, sizes, DVC hashes and source Git commit before transferring.
- Compare durable receipts with paginated GitHub asset metadata. Require `uploaded`, expected bytes and SHA-256. Reuse matches. Reconcile uncertain uploads by exact asset name before retrying. A `starter` entry can already show its expected size.
- Preserve complete staging files for unverified uploads across a retry. Validate the original size and content hash. Rclone may preallocate partial files, so apparent size alone cannot certify a download. Once every part of a pack has a verified receipt, remove that pack's temporary pull and packaging files before reusing its staging space.

## Names, index and duplicates

- Name assets by the project's convention in the backup record. Rename an existing asset through the API
  (`PATCH repos/<repo>/releases/assets/<id>`, no byte transfer), rewrite every manifest that cites the old name, upload a
  `<tag>-rename-map.csv`, and keep local manifest copies in step. Rename only after every running notebook or job that
  downloads that release by name has finished.
- Keep one release index that labels each asset official, parent (earlier session of the official chain), trial (run
  replaced by a rerun or outside the official tables) or duplicate. One official ref per cell. Label rather than move bytes.
  Delete an exact duplicate (same digest, or same file SHA-256 per manifest) after the kept copy is verified.
- In a public repository, keep the release a draft until every packed file has passed the credential scan.

## Tune throughput

- Measure source download, packaging and verified GitHub upload separately, with byte counts and elapsed time. Check CPU, RAM and actual free SSD space. Wi-Fi link speed measures the local link.
- Reuse local DVC objects and checkpoint copies when their hashes match the frozen inventory. Index by size first to avoid reading unrelated files.
- For OneDrive reads limited by a shared HTTP/2 connection, run [the range benchmark](scripts/benchmark-ranges.py) on one representative remote file. Compare equal bytes and SHA-256 across connection counts. Trial the fastest measured count with rclone's `--disable-http2`, `--multi-thread-streams` and a cutoff and chunk size appropriate to the object size. Recheck full-object speed and throttling during the real run.
- Increase independent transfer workers until verified bytes per second level off or retries rise. Budget staging for each in-flight source plus its largest output part and reserve disk headroom. With spare CPU, compare fast zstd against raw output on representative data. Enable compression when time saved on upload exceeds packaging cost.
- Pack small DVC objects at their content-addressed paths. Split oversized objects into ordered parts. Keep stable names and deterministic packaging across retries. Check GitHub's current size and asset count limits. [GitHub Releases limits](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)
- Use `codex-long-jobs` for prolonged transfers. Persist per-asset receipts, source-hash results and phase durations. After a host reboot, confirm live process identity and reconcile remote assets before relaunching. Prefer completion notifications to model polling.

## Verify and publish

- Review public assets for embedded credentials. When redaction is authorized, record original-to-replacement hashes in the manifest, test the restore mapping and preserve the original in its authorized store.
- Verify every source path is represented, including any recorded redactions. Check GitHub SHA-256 and byte counts for every asset and the manifest. Download and restore a real sample using the documented entry point before publishing. Cover both compressed and split recovery when introducing either format. [GitHub asset metadata](https://docs.github.com/en/rest/releases/assets)
- Treat disk cleanup as a separate owner-authorized phase. After publication and restore verification, remove only identified redundant local data. For DVC cache cleanup, match object hashes, check hardlinks and coordinate with the DVC repo lock. Record files removed and actual free-space change.
