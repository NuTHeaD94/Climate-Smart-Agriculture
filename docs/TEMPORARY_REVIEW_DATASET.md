# Temporary 2005-2022 review dataset

This is a temporary label-only demonstration copy, not a genuine or verified
historical dataset for 2005-2022.

Year labels from 1997 through 2014 are shifted forward by eight years:

- 1997 -> 2005
- 1998 -> 2006
- ...
- 2014 -> 2022

Any year outside 1997-2014 is left unchanged. In
`india_crop_production_district.csv`, this leaves 562 records labeled 2015.
Consequently, do not interpret every review year label as a uniform shift or as
an updated historical observation.

No crop, state, season, area, production, yield, fertilizer, irrigation, or
other non-year observation values were changed, and no rows were added or
removed. The static fertilizer and irrigation CSV files contain no year column
and are unchanged.

## Files

- Original backups: `data/backups/original_raw/`
- Temporary copies: `data/review_2005_2022/`
- Manifest: `data/review_dataset_manifest.json`
- Dashboard evaluation split: `data/processed/test.csv` (derived from the temporary review data)
- Original model backup: `models/backup_original_model/`

The public-repository allowlist excludes the original backups and model backup;
they remain local and are not required for inference. The included held-out
test split uses the same temporary review-year labels and is not an independent
historical data update.

## Switch modes in the original workspace

Activate temporary review mode:

```powershell
py -3.14 scripts\switch_dataset.py review
```

Restore original year labels:

```powershell
py -3.14 scripts\switch_dataset.py original
```

The public-repository allowlist omits original CSV backups and original model
backups. Therefore the restore command works only in the original workspace
where `data/backups/original_raw/` and `models/backup_original_model/` are
present; a fresh public clone cannot restore files that were intentionally
excluded.

After switching datasets, retrain or restore matching model artifacts:

- Review mode: retrained artifacts are in `models/`
- Original mode: restore artifacts from `models/backup_original_model/`

The eight-crop restriction remains permanent in both modes.
