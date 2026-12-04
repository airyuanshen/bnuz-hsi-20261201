# Canopy data attribution

**Source dataset** · Meta and World Resources Institute. *Version 2 High Resolution Canopy Height Maps (CHMv2)*, 2026. Source imagery for CHM © 2016 Vantor. Accessed 2026-12-04. The AWS registry lists the dataset under CC BY 4.0. [AWS registry](https://registry.opendata.aws/dataforgood-fb-forestsv2/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Methods paper](https://arxiv.org/abs/2603.06382)

**Campus subset** · Tile `1321222230`. Source image date over the evaluated campus area is 2019-09-23. The upstream tile was cropped, bilinearly reprojected to the v3 EPSG:4326 grid, and grouped into support tiers. [Canopy GeoTIFF source](https://dataforgood-fb-data.s3.us-east-1.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm/1321222230.tif) · [Acquisition metadata](https://dataforgood-fb-data.s3.us-east-1.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/metadata/1321222230.geojson)

| Support code | Meaning |
| :-- | :-- |
| `0` | Height ≤ 1 m |
| `2` | Height > 1 m and < 3 m |
| `3` | Height ≥ 3 m |
| `255` | NoData |

`campus_chm_support.tif` stores ordered codes. Their order preserves the minimum and maximum threshold decisions used by E21. The project’s MIT license covers its source code. The CHMv2 subset carries its dataset attribution and license. The original UAV reflectance cubes are supplied separately by the data provider.
