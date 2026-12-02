# M11 TEST output backup (post-closure)

Status: **M11_TEST_OUTPUT_BACKUP_VERIFIED**

This record is additive. It modifies no M11 closure, raw scores, tables, figures, R9 authority, M10 checkpoints, thresholds, banks or earlier audits. There was no TEST inference, no face image read and no metric recomputation.

| | Source | Destination |
|---|---|---|
| Host | nd-System-Product-Name | cong-ThinkBook-16-G7-AHP |
| Disk | sda One Touch w/PW 00000000NT1E2FB3 usb | nvme0n1 WD PC SN740 SDDPMQD-1T00-1101 241034410500 nvme |
| Partition / UUID | /dev/sda2 / `608647d2-9cb0-45b0-b999-73c080ba909b` | /dev/nvme0n1p7 / `c8424159-6288-4427-a678-66df78f61bbb` |
| Path | `/media/ext_data/student20261_gpat_m11_test_eval` | `/home/cong/GPAT_TransferBench_checkpoint_backup/m11_test_outputs/student20261_gpat_m11_test_eval` |
| Files / dirs | 169 / 35 | 169 / 35 |
| Bytes | 16253804 | 16253804 |

Closure commit `01b2b982103fa1e59c6ca48b62ba8eee1f283aa0`. Closure JSON sha256 `4d02b19748e29938459eb2417b229412d3c47266afc0b18aeb8bcd9c1ee20129`. TEST output inventory sha256 `1b11a30f3e30d837093a49b1557978c8f180b58099e81dd733d3ec8c6487dda6`. ACTIVE authority `a273ace2b75cb2e6168d972f43c70bf6ad10352269ac56682aaf7a8283669e8a`.

## Gates and checks
- `G01_absolute_no_traversal`: PASS
- `G02_no_symlink_in_path`: PASS
- `G03_not_project_or_m10_backup_root`: PASS
- `G04_dest_does_not_exist`: PASS
- `G05_parent_private_and_user_owned`: PASS
- `G06_capacity`: PASS
- `G07_physically_distinct_device`: PASS
- `G08_closure_intact`: PASS
- `G09_source_only_regular_files_and_dirs`: PASS
- `G10_source_equals_committed_inventory`: PASS
- `V01_every_file_verified`: PASS
- `V02_no_missing_files`: PASS
- `V03_no_extra_files`: PASS
- `V04_directory_structure_preserved`: PASS
- `V05_file_count_equal`: PASS
- `V06_total_bytes_equal`: PASS
- `V07_source_unchanged`: PASS
- `V08_mtimes_preserved`: PASS
- `V09_private_permissions`: PASS

## Commands
- Copy (exit 0): `python3 -I tools/m11_test_output_backup.py copy --host student20261@10.31.131.201 --dest /home/cong/GPAT_TransferBench_checkpoint_backup/m11_test_outputs --owner-authorization M11_TEST_OUTPUT_BACKUP`. The pipeline exit codes are ssh/tar-c 0 and tar-x 0; every command is listed in BACKUP_MANIFEST.json.
- Independent system check (exit 0): `sha256sum --strict -c` against the inventory taken from commit 01b2b98 gives 169 OK and 0 FAILED (`independent_sha256sum_check.txt`).
- Tool re-verification (exit 0): PASS, 169 files, 16253804 bytes (`M11_TEST_OUTPUT_BACKUP_REVERIFICATION.json`).
- M10 checkpoint backup (exit 0): still R8_BACKUP_VERIFIED, and unchanged from the committed reverification.

Timestamps (UTC): copy 2026-12-02T08:01:40.253399Z to 2026-12-02T08:01:54.690477Z; verification 2026-12-02T08:01:54.692294Z.

Manifest: `/home/cong/GPAT_TransferBench_checkpoint_backup/m11_test_outputs/BACKUP_MANIFEST.json` (0400) and its repository copy `BACKUP_MANIFEST.json`, sha256 `6aa065c2e9c5f90f0ec1e5dde25031ced9331852edd2f35b9f2a1b6e0c542914`.
