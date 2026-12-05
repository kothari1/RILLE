# Soil model: methods paragraph

This is a drop-in methods text for papers that use `SoilSpec.lunar_regolith_firm()` from `codex/aditya-slip` @ 63fb875. Numbers are compact-four on MuJoCo 4.0.1 CPU, from `benchmarks/soil/lunar-firm-curves.json`.

---

Wheel–terrain interaction uses a rigid-wheel terramechanics model layered on MuJoCo contact. MuJoCo supplies only each wheel's normal load (frictionless `condim=1` wheel contacts). Each 2.5 ms step then applies longitudinal and lateral soil forces at the contact point:

- **Traction:** Janosi–Hanamoto shear traction on a Mohr–Coulomb capacity (Janosi & Hanamoto 1961).
- **Lateral force:** a slip-angle lateral force, with a friction-circle cap on the combined force.
- **Sinkage and resistance:** Bekker rigid-wheel sinkage and compaction resistance (Bekker 1969).

Soil parameters are literature values, not field-calibrated:

- **Strength:** cohesion c = 0.52 kPa and friction angle φ = 42° are the *Lunar Sourcebook*'s recommended typical in-situ values for the upper 15 cm of intercrater regolith (Carrier, Olhoeft & Mendell 1991, Table 9.12).
- **Moduli:** the pressure–sinkage moduli (n = 1, k_c = 2.8 kN/m^(n+1), k_φ = 820 kN/m^(n+2)) and the shear-deformation modulus K = 1.02 cm are the firm end of the Lunar Roving Vehicle design ranges of Costes, Farmer & George (1972).

The combined set is not one published soil type. The nearest single published set is Boeing soil type C1 (c = 0.35 kPa, φ = 39°, K = 1.02 cm), which gives 5.3% slip on flat ground in our model, against 4.6% for the combined set.

On the 0.17 m-radius, 0.105 m-wide wheels of the compact-four rover, the combined set gives slip of 4.6%, 9.1%, 14.6% and 21.3% at 0°, 5°, 10° and 15° uphill. On a cross-slope, the rover drifts sideways at 4%, 9% and 14% of forward speed at 5°, 10° and 15°. Within published ranges, about 4.6% is the lowest flat-ground slip this small wheel reaches. Its flat-ground slip is set mainly by K and by compaction resistance, which is about 10% of weight. The measured 2–3% for the Apollo LRV (Carrier et al. 1991, p. 526) was for a much larger wire-mesh wheel.

As a sensitivity case we report the softer Sourcebook Table 9.14 set (after Costes et al. 1972): c = 0.17 kPa, φ = 35°, K = 1.78 cm, k_c = 1.4 kN/m². It gives 11.6% flat slip.

**Source caveat:** the Costes et al. (1972) ranges and the Boeing soil types were taken from Carrier (2006), which tabulates them. They were not read in the original NASA TR R-401. Tables 9.12 and 9.14 were read from the *Lunar Sourcebook* directly.

**Limitation.** On non-planar heightfields the soil model overstates slip, through two mechanisms. Both were measured on synthetic 0.10 m-post heightfields at 0.1 m/s with compact-four (`codex/aditya-slip-hfield` @ 1b8afdd, `benchmarks/soil/hfield-load-sharing.json`).

- **Three-wheel rocking.** The suspension-less four-wheel chassis rocks onto three wheels on warped ground. The unloaded wheel provides no traction, and the overloaded wheels sink further. An opt-in idealized load-equalizing suspension for the soil forces (`load_sharing="mean"`) removes this: slip on a warped 5 m sinusoid falls from up to 7.7% to 5.0%. The planar reference at the p95 local slope is 8.2%, and the plane and 2° tilts are unchanged within 0.02 points.
- **Wheel-scale roughness, not fixed.** On a random field with about 1 cm bumps at about 0.3 m correlation length (RMS slope 1.5°), slip stays at 16–17% with load sharing (20–21% without), against a 7% planar reference. The bumps are about the size of the 6 mm static sinkage. Wheels repeatedly unload and strike them, because the model has no terrain deformation.

For this reason the soil model was not used for policy training. Two possible future fixes:
- smooth the heightfield the wheel contacts see at the sinkage or contact-patch scale;
- treat the heightfield as the soil surface with compliant, sinkage-consistent contact, so sub-sinkage roughness is absorbed.

**References**

- Bekker, M. G. (1969). *Introduction to Terrain-Vehicle Systems*. University of Michigan Press.
- Carrier, W. D. III, Olhoeft, G. R., & Mendell, W. (1991). Physical properties of the lunar surface. In *Lunar Sourcebook*, ch. 9. Cambridge University Press. Tables 9.12 (p. 510) and 9.14 (p. 529); LRV slip on p. 526.
- Carrier, W. D. III (2006). *Lunar Soil Simulation and Trafficability Parameters*. Lunar Geotechnical Institute.
- Costes, N. C., Farmer, J. E., & George, E. B. (1972). *Mobility Performance of the Lunar Roving Vehicle: Terrestrial Studies – Apollo 15 Results*. NASA TR R-401.
- Janosi, Z., & Hanamoto, B. (1961). The analytical determination of drawbar pull as a function of slip for tracked vehicles in deformable soils. *Proc. 1st Int. Conf. Terrain-Vehicle Systems (ISTVS)*.
