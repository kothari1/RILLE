# Chang’e-4 terrain and validation

Atlas-039 combines map-referenced orbital products for regional structure with in-situ rover stereo for local geometry and appearance. It preserves the ancestry of the inherited detailed ground, a separate 5 m orbital terrain arm, and the reversible seeded placement of reconstructed rock shapes. The terrain and illumination interfaces support direct tests at the spatial scale and observation footprint of each source.

| Check | Result | Scope |
| --- | --- | --- |
| Bake and ground continuity | 441 tiles, 7,056 windows, 840 audited shared edges. Zero elevation residual at the checked shared-edge samples. | Frozen representation. The 5 cm grid is sampling density. Independent 5 cm physical qualification covers zero cells. |
| Flight rock, Q051 | 28.82 mm P95 optical-depth residual on 166 supported rays of 400 fixed rays. | Compact shape and local camera gauge. Stereo supports the visible front. |
| Flight crater, Q018 | 1.440 m P95 optical-depth residual over 45,801 of 158,964 eligible rays in the retained release check. | Local camera gauge with incomplete support. A historical image alignment scored 0.373 px P95 on 102 held features, with map candidates 8.43 m apart. |
| Occlusion completion under two Suns | Q032 balanced accuracy 87.15% to 95.34%. Opposite-Sun C055 85.33% to 75.29%. | Fixed receiver masks per view. Both directions matter. |
| Rock library | 95 flight-derived shape prototypes. | Shape support, inferred placement and inferred surface completion have different provenance. |

An orbital-resolution audit should name the exact product, map datum, native GSD, camera model, independent control and held-out footprints. Report held-out planimetric residuals in pixels and metres separately from vertical residuals, plus uncertainty and coverage. Published CE-4 regional maps include a 0.9 m/pixel orthomosaic. The named LROC landing-site DTM product lists a 5 m/pixel orthophoto. Cite each scale with its product. [Di et al. CE-4 topography](https://doi.org/10.5194/isprs-archives-XLII-2-W13-1383-2019) · [LROC DTM product](https://data.lroc.im-ldi.com/lroc/view_rdr/NAC_DTM_CHANGE4)

The full atlas, flight products and evaluator reference data have separate access and redistribution terms. The public quickstart uses a project-authored two-tile scene. The portable scaling reference describes its archived independent-world workload.
