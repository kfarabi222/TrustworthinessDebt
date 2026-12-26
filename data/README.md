# Data

`noaa_first_1000.csv` holds 1,000 levels of radiosonde soundings from Cape Canaveral, Florida
(station USM00074794, WMO 74794) in the Integrated Global Radiosonde Archive, version 2, of the
NOAA National Centers for Environmental Information (doi:10.7289/V5X63K0Q). They are the rows of
an earlier run time check of this station and are used here unchanged.

| Column | Meaning |
|---|---|
| `Time (UTC)` | launch time of the sounding that the level belongs to |
| `Row` | row number in this file |
| `NOAA Data Sheet Row` | row in the source spreadsheet |
| `Date`, `Hour (UTC)` | launch date and hour |
| `Altitude (m)` | altitude of the level |
| `Temperature (C)`, `Temperature (K)` | temperature of the level (only Celsius is used) |
| `Split` | Train (rows 1 to 350), Validation (351 to 700), Test (701 to 1,000) |
| `Test Group` | test window 1 to 15 (20 consecutive levels each) |

The code assigns each sounding to the split of its first row. One sounding crosses row 350 and
goes to training; the last validation sounding holds a single level and is dropped.
