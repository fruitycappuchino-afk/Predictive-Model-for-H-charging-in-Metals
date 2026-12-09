"""
Simple Streamlit front end for H_charging_predict.py
Run:  streamlit run app.py
Keep H_charging_predict.py and tem_bridge.py next to this file; put this folder inside slp/ next to auto_scale/
so the TEM precipitate scripts are found (or set TEM_SCRIPTS_DIR).
Loads only the supplied reference JSON. Other materials retain zero placeholders.
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import H_charging_predict as hcp
import tem_bridge as tb
import validation as val
from microstructure_bridge import run_measurement
from manual_precipitates import populations_from_rows
from app_parameters import (load_parameters, microstructure_defaults, predict_with_parameters,
                            defaults_for, boundary_kind, has_tds_traps, prepare_inputs)

TEM_DIR = tb.find_tem_dir()
DEFAULT_SPECIMEN_MM = (10.0, 10.0, 0.5)

st.set_page_config(page_title="H charging predictor", page_icon="⚗️", layout="wide")


def show(v, spec=".4g"):
    return "—" if v is None else format(v, spec)


def guess_phase(group_key, options):
    """Default JSON phase for a TEM particle group (by name); '(ignore)' if nothing fits."""
    want = {"gpp": ("gamma_double_prime", "gdp", "double"), "round": ("gamma_prime",),
            "discs": ("carbide", "nbc", "tic", "mc", "precip")}[group_key]
    for i, o in enumerate(options):
        if any(w in o.lower() for w in want) and not (group_key == "round" and "double" in o.lower()):
            return i
    return 0


@st.cache_data(show_spinner=False, max_entries=8)
def cached_tem(image_bytes, name, sample, tem_dir, px, bar, roi):
    try:
        return tb.run_tem(image_bytes, name, sample, tem_dir, px_nm=px, bar=bar, roi=roi)
    except Exception as exc:
        return {"ok": False, "error": str(exc), "log": ""}


@st.cache_data(show_spinner=False, max_entries=8)
def cached_micro(data, name, material, kind):
    return run_measurement(data, name, material, kind)


# ---------------------------------------------------------------- parameter file
st.title("Hydrogen charging predictor")

try:
    db_file = load_parameters()
except Exception as e:
    st.error(f"Could not read the parameter file: {e}")
    st.stop()
meta = db_file.data.get("_meta", {})
if meta.get("synthetic"):
    st.warning("Synthetic test parameter file — for trying the interface only. Results are not real.")

left, right = st.columns([1, 1.3], gap="large")

# ---------------------------------------------------------------- inputs
with left:
    phases = []
    a, b = st.columns(2)
    material = a.selectbox("Material", db_file.materials)
    phases = list(db_file.get(material, "precipitate_traps") or {})
    conds = []
    for key in ("boundary_trap", "shallow_trap_tds"):
        pc = db_file.get(material, f"{key}.per_condition")
        if isinstance(pc, dict):
            conds += [c for c in pc if c not in conds]
    if material == "IN718":
        condition = b.selectbox("Condition", ["wrought", "AM_random_average"],
                                format_func={"wrought": "Wrought", "AM_random_average": "AM"}.get)
    elif db_file.data["materials"][material].get("conditions"):
        condition = b.selectbox("Condition", db_file.data["materials"][material]["conditions"],
                                format_func=lambda c: c if c.isupper() else c.title())
    elif conds:
        condition = b.selectbox("Condition", conds)
    else:
        condition = "default"                     # the JSON defines no conditions for this material
        b.text_input("Condition", "— (none in JSON)", disabled=True)
    default_length, default_rho = microstructure_defaults(db_file, material, condition)
    defaults = defaults_for(material, condition)
    kind = boundary_kind(db_file, material, condition)
    separate_dislocations = db_file.get(material, "dislocation_trap.separate_trap", True) is not False
    specimen = db_file.data["materials"][material].get("validation_data", {}).get("specimen", {})
    specimen_mm = specimen.get("TDS_specimen_mm", DEFAULT_SPECIMEN_MM)
    placeholder_paths = db_file.inputs(material).get("_placeholder_paths", [])
    if placeholder_paths:
        st.info(f"{material} is a placeholder. Missing values are shown as 0; calculations are unavailable until completed.")
        with st.expander("Material parameters (0 = missing placeholder)"):
            st.json(db_file.inputs(material))

    raw_material = db_file.data["materials"][material]
    st.caption(f"{raw_material.get('name', material)} · {raw_material.get('matrix', '')} · "
               f"charging law {val.charging_law_text(db_file, material)}")
    flags = val.json_flags(db_file, material)
    if flags:
        with st.expander(f"JSON flags for {material} ({len(flags)})"):
            for fid, text in flags:
                st.markdown(f"- **{fid}**: {text or '_referenced in the JSON but not defined in its flags list_'}")

    with st.container(border=True):
        st.markdown("**Charging**")
        temperature_C = st.number_input("Temperature (°C)", value=float(defaults["T_C"]), min_value=-273.14, step=5.0,
                                        key=f"temperature_{material}_{condition}",
                                        help="Charging temperature used for diffusion and trap equilibrium. "
                                             f"Default: {defaults['src'].get('T_C', '—')}.")
        t_range = val.temperature_range_C(db_file, material)
        if t_range and not t_range[0] <= temperature_C <= t_range[1]:
            st.warning(f"{temperature_C:g} °C is outside the {t_range[0]} to {t_range[1]} °C range stated for "
                       "the lattice D0/E_L in the JSON; diffusion is extrapolated.")
        ppm = st.number_input("Target H (wppm)", value=float(defaults["ppm"]), min_value=0.0, format="%.4g",
                             key=f"ppm_{material}_{condition}",
                             help=f"Default: {defaults['src'].get('ppm', '—')}.")

        st.markdown("**Sample dimensions**")
        a, b, c = st.columns(3)
        sample_length_mm = a.number_input("Sample length (mm)", value=float(specimen_mm[0]), min_value=0.0,
                                          format="%.4g", key=f"sample_length_{material}")
        sample_width_mm = b.number_input("Sample width (mm)", value=float(specimen_mm[1]), min_value=0.0,
                                         format="%.4g", key=f"sample_width_{material}")
        thick_mm = c.number_input("Thickness (mm)",
            value=float(specimen.get("ground_to_final_thickness_mm", specimen_mm[2])),
            min_value=0.0, format="%.4g", key=f"sample_thickness_{material}")
        faces = st.selectbox("Faces charged", [2, 1],
            help="One or two broad rectangular faces. Edges are assumed masked.")
        st.caption("Reference dimensions for all cases: 10 × 10 × 0.5 mm. IN718 dimensions come from the supplied JSON; "
                   "the same dimensions are used as defaults for SS316 and linepipe. "
                   "Thickness sets the diffusion distance; length and width set the charged face area and total current. "
                   "This model assumes a flat rectangular sample with masked edges.")

        st.markdown("**Microstructure**")
        micro_mode = st.radio(f"{kind.title()} size input", ["Reference default", "Image", "Manual"],
                              horizontal=True, key=f"micro_mode_{material}_{condition}")
        if phases:
            precip_mode = st.radio("Precipitate input", ["Reference default", "TEM image", "Manual"],
                                   horizontal=True, key=f"precip_mode_{material}",
                                   help="Reference default = no precipitate traps added.")
        else:
            precip_mode = "Reference default"
            st.caption(f"No precipitate traps for {material} in the JSON "
                       f"({raw_material.get('model_choices_from_user', {}).get('precipitates_note', 'none listed')})")
        quantity_method = "Counts"
        if precip_mode == "Manual":
            quantity_method = st.radio("Precipitate quantity", ["Counts", "Volume fraction"], horizontal=True)
        L_um, rho_d = default_length, default_rho
        if separate_dislocations:
            rho_d = st.number_input("Dislocation density (m⁻²)", value=float(default_rho), min_value=0.0,
                                    format="%.3g", key=f"rho_d_{material}_{condition}",
                                    help=f"Default: {defaults['src'].get('rho_d', '—')}.")
            st.caption(f"Default {kind} size: {L_um:g} µm · default dislocation density: {default_rho:.1e} m⁻²")
        else:
            st.caption(f"Default {kind} size: {L_um:g} µm · dislocations are counted inside TDS trap 2 (no separate trap)")
        inputs_json = db_file.inputs(material)
        twin_fraction, relative_density, cementite_Sv = None, None, None
        if "twin_fraction_counted" in inputs_json and condition == "wrought":
            twin_fraction = st.number_input("Twin fraction counted in the grain size", min_value=0.0, max_value=0.99,
                value=float(inputs_json["twin_fraction_counted"]), step=0.05, key=f"twin_{material}",
                help="JSON twin_treatment: S_v = (2/L)(1 − f). f = share of the measured boundary length that is "
                     "coherent Σ3 twin AND was counted in L. 0 (JSON default) when L already ignores twins.")
        if condition in inputs_json.get("relative_density_runtime", []):
            relative_density = st.number_input("Relative density", min_value=0.5, max_value=1.0, value=1.0,
                step=0.001, format="%.4f", key=f"reldens_{material}_{condition}",
                help="JSON: N_L = 1.43e5 × relative density and ρ = 8000 × relative density (run-time input).")
        if "interface_traps" in inputs_json:
            fc = inputs_json["interface_traps"]["ferrite_cementite"]
            cementite_um = st.number_input("Ferrite/cementite interface area S_v (µm²/µm³)", min_value=0.0,
                value=0.0, format="%.4g", key=f"cementite_{material}",
                help=f"JSON pearlite/cementite interface trap: Eb = {fc['Eb_kJ_mol']} kJ/mol, "
                     f"Γ = {fc['Gamma_sites_per_m2']:.3g} sites/m². 0 = not included.")
            cementite_Sv = cementite_um * 1e6
        with st.expander("Where the defaults come from"):
            st.markdown("\n".join(f"- **{label}**: {defaults['src'].get(key, '—')}" for key, label in (
                ("ppm", "Target H"), ("T_C", "Temperature"), ("length_um", f"{kind.title()} size"),
                ("rho_d", "Dislocation density"))))
        micro_img = None
        if micro_mode == "Image":
            micro_img = st.file_uploader(f"{kind.title()} micrograph",
                type=["tif", "tiff", "png", "jpg", "jpeg", "bmp", "dm3", "dm4"],
                key=f"micro_{material}_{condition}")
            st.caption("Pixel conversion is automatic from metadata or the scale bar.")
        elif micro_mode == "Manual":
            L_um = st.number_input(f"{kind.title()} size (µm)", value=default_length, min_value=0.0,
                                   key=f"manual_length_{material}_{condition}")

        prof = tb.profile_for(material)
        tem_img, foil_nm = None, 0.0
        manual_rows, examined_area = None, 0.0
        if precip_mode == "TEM image" and TEM_DIR is not None and prof is not None:
            tem_img = st.file_uploader("Precipitate TEM image (optional)",
                type=["tif", "tiff", "png", "jpg", "jpeg", "bmp", "dm3", "dm4"])
            foil_nm = st.number_input("TEM foil thickness (nm)", value=0.0, min_value=0.0,
                help="Required only to convert TEM particle counts to volume fraction. 0 = sizes only.")
            st.caption("Foil thickness is the depth of the thin TEM specimen—not the charging sample thickness. "
                       "It converts image counts into a 3D precipitate density.")
        elif precip_mode == "TEM image":
            st.caption("TEM analysis is unavailable for this material or the image scripts were not found.")
        elif precip_mode == "Manual":
            st.caption("Enter a row per phase or size bin. γ″/carbides use discs; γ′ uses spheres (thickness ignored).")
            columns = ["Phase", "Diameter (nm)", "Thickness (nm)",
                       "Count" if quantity_method == "Counts" else "Volume fraction (%)"]
            initial = pd.DataFrame([{c: phase if c == "Phase" else 0.0 for c in columns} for phase in phases])
            manual_rows = st.data_editor(initial, num_rows="dynamic", hide_index=True, use_container_width=True,
                key=f"manual_precip_{material}_{quantity_method}", column_config={
                    "Phase": st.column_config.SelectboxColumn(options=phases, required=True),
                    "Count": st.column_config.NumberColumn(min_value=0, step=1),
                    "Diameter (nm)": st.column_config.NumberColumn(min_value=0.0),
                    "Thickness (nm)": st.column_config.NumberColumn(min_value=0.0),
                    "Volume fraction (%)": st.column_config.NumberColumn(min_value=0.0, max_value=100.0)})
            if quantity_method == "Counts":
                examined_area = st.number_input("Examined image area (µm²)", value=0.0, min_value=0.0,
                    help="Area over which the entered precipitates were counted, not the charging sample area.")
                foil_nm = st.number_input("TEM foil thickness (nm)", value=0.0, min_value=0.0)
                st.caption("Counts need the examined area and TEM specimen thickness to estimate volume fraction. "
                           "If volume fraction is already known, choose Volume fraction to omit both.")
        st.caption("Image-processing settings and phase profiles are selected automatically. "
                   "IN718 reference inputs use the TDS-fitted traps; manual or image-derived microstructure, "
                   "and SS316/linepipe, use microstructure traps (S_v × Γ, ρ_d / b).")
        group_cfg = {}
        if prof:
            for key, label, shape in tb.GROUPS[prof]:
                options = ["(ignore)"] + phases
                group_cfg[key] = dict(phase=options[guess_phase(key, options)], fv=None,
                                     assume=None, shape=shape, label=label)
        tem_px, tem_bar, tem_roi = None, "", "none"
        rough = 1.0

        run = st.button("Run", type="primary", use_container_width=True, disabled=bool(placeholder_paths))

# ---------------------------------------------------------------- run + results
with right:
    if not run:
        st.info("Fill in the inputs and press **Run**.")
        st.stop()

    db = load_parameters()
    if ppm <= 0:
        st.error("Enter a target H concentration greater than 0.")
        st.stop()
    if min(sample_length_mm, sample_width_mm, thick_mm) <= 0:
        st.error("Enter a sample length, width, and thickness greater than 0.")
        st.stop()
    charged_area_cm2 = faces * sample_length_mm * sample_width_mm / 100.0
    if micro_mode == "Image" and micro_img is None:
        st.error("Upload a micrograph or choose Reference default / Manual.")
        st.stop()
    if micro_mode == "Manual" and L_um <= 0:
        st.error(f"Enter a {kind} size greater than 0.")
        st.stop()
    if precip_mode == "TEM image" and tem_img is None:
        st.error("Upload a TEM image or choose Reference default / Manual.")
        st.stop()

    measurement_summary = f"\nManual {kind} size: {L_um:.6g} µm\n" if micro_mode == "Manual" else ""
    if micro_img is not None:
        with st.spinner(f"Measuring {kind} size and detecting scale…"):
            measured = cached_micro(micro_img.getvalue(), micro_img.name, material, kind)
        if not measured["ok"]:
            st.error("Could not measure the micrograph. Use an original image with readable scale metadata or a scale bar.")
            st.code(measured["error"], language=None)
            st.stop()
        L_um = measured["length_um"]
        st.metric(f"Measured {kind} size", f"{L_um:.4g} µm")
        st.caption(f"Calibration: {measured['pixel_size_um']:.5g} µm/px ({measured['calibration']})")
        with st.expander("Micrograph measurement and scale check"):
            for label, data in measured["images"].items():
                st.image(data, caption=label, use_column_width=True)
        measurement_summary = (f"\nMeasured {kind} size: {L_um:.6g} µm"
            f"\nCalibration: {measured['pixel_size_um']:.6g} µm/px ({measured['calibration']})\n")

    # ---- TEM image -> precipitate populations
    pops, tem, tem_rows = [], None, []
    if manual_rows is not None:
        try:
            pops, manual_report = populations_from_rows(manual_rows.to_dict("records"), phases,
                quantity_method, examined_area, foil_nm)
        except (ValueError, TypeError) as exc:
            st.error(str(exc))
            st.stop()
        st.subheader("Manual precipitates")
        st.dataframe(pd.DataFrame(manual_report), hide_index=True, use_container_width=True)
        measurement_summary += "\nManual precipitates:\n" + pd.DataFrame(manual_report).to_string(index=False) + "\n"
        if quantity_method == "Counts":
            measurement_summary += f"Examined image area: {examined_area:g} µm²\nTEM foil thickness: {foil_nm:g} nm\n"
    if tem_img is not None:
        with st.spinner("Running the TEM precipitate analysis…"):
            tem = cached_tem(tem_img.getvalue(), tem_img.name, prof, str(TEM_DIR), tem_px,
                             tem_bar.strip() or None, tem_roi)
        if not tem["ok"]:
            st.error(f"TEM analysis failed: {tem['error']}  \nUse an original calibrated image with a readable scale bar.")
            with st.expander("Script log"):
                st.code(tem["log"][-4000:], language=None)
            st.stop()
        for key, cfg in group_cfg.items():
            g = pd.DataFrame(tem["groups"][key])
            n = tem["n_counted"][key]
            row = {"Group": cfg["label"], "Phase": cfg["phase"], "n": len(g),
                   "N_A (/µm²)": n / tem["area_um2"] if tem["area_um2"] else None,
                   "2a median (nm)": g["diameter_nm"].median() if len(g) else None,
                   "2b median (nm)": g["thickness_nm"].median() if len(g) and g["thickness_nm"].notna().any() else None}
            if cfg["phase"] == "(ignore)" or len(g) == 0:
                tem_rows.append(row)
                continue
            fv, notes = cfg["fv"], []
            if fv is None:
                if not foil_nm or foil_nm <= 0:
                    row["notes"] = "Sizes only: foil thickness not supplied; population not added to charging model."
                    tem_rows.append(row)
                    continue
                try:
                    fv, notes = tb.volume_fraction(g, cfg["shape"], n, tem["area_um2"], foil_nm)
                    if not 0 < fv <= 1:
                        raise ValueError("Estimated volume fraction is outside 0–1; check foil thickness and image calibration.")
                except (ValueError, ZeroDivisionError) as exc:
                    st.error(f"{cfg['label']}: {exc}")
                    st.stop()
            always_coherent = db.get(material, f"precipitate_traps.{cfg['phase']}.always_coherent", False)
            lim = float("inf") if always_coherent else db.coherency_limit_m(material, cfg["phase"])
            row.update({"f_v": fv, "coherency limit (nm)": None if lim is None or always_coherent else lim * 1e9,
                        "coherent (n)": len(g) if always_coherent else int((g["diameter_nm"] <= lim * 1e9).sum()) if lim is not None else None,
                        "notes": "; ".join(notes)})
            tem_rows.append(row)
            d_m, h_m = tb.population_inputs(g, cfg["shape"])
            pops.append(hcp.PrecipitatePopulation(cfg["phase"], volume_fraction=fv, diameters_m=d_m,
                                                  thicknesses_m=h_m, shape=cfg["shape"],
                                                  assume_if_no_limit=cfg["assume"]))

    res = None
    run_micro = hcp.Microstructure(boundary_length_scale_m=None if not L_um else L_um * 1e-6,
                                   dislocation_density_m2=rho_d, precipitates=pops)
    run_options = hcp.TrapOptions(density_mode="tds_fit" if (micro_mode == "Reference default" and not pops
                                                             and has_tds_traps(db, material, condition))
                                  else "microstructure")
    run_extras = dict(relative_density=relative_density, twin_fraction=twin_fraction,
                      cementite_Sv_m2_m3=cementite_Sv)
    try:
        res = predict_with_parameters(
            material, condition, run_micro,
            hcp.ChargingConditions(T_K=temperature_C + 273.15, thickness_m=thick_mm * 1e-3, ppm_target=ppm,
                                   roughness_factor=rough, faces_charged=faces),
            db=db, options=run_options, **run_extras)
    except hcp.MissingInputError as e:
        micro_missing = [i for i in e.items if i.startswith("Microstructure")]
        file_missing = [i.split("  ")[0] + " = " for i in e.items if not i.startswith("Microstructure")]
        if micro_missing:
            st.error("A grain size or cell spacing is required. Upload a calibrated micrograph for this condition.")
        if file_missing:
            st.error("Required parameters are missing from the bundled file:")
            st.code("\n".join(file_missing), language=None)
    except Exception as e:
        st.error(f"{type(e).__name__}: {e}")

    if res is not None:
        a, b = st.columns(2)
        a.metric("Current density", f"{show(res.i_mA_cm2)} mA/cm²")
        b.metric("Charging time", f"{show(res.time_h)} h", help=f"{show(res.time_days)} days")
        a.metric("Required lattice C_L", f"{show(res.C_L_required_mol_m3)} mol/m³")
        b.metric("D_eff", f"{show(res.D_eff_m2_s, '.3g')} m²/s")
        total_current_mA = None if res.i_mA_cm2 is None else res.i_mA_cm2 * charged_area_cm2
        a.metric("Charged face area", f"{show(charged_area_cm2)} cm²")
        b.metric("Total current", f"{show(total_current_mA)} mA")
        st.caption("Total current = geometric current density × charged face area. "
                   "The current density already includes the supplied model's roughness correction.")

    if res is not None and res.traps:
        t = pd.DataFrame(res.traps)
        lattice = pd.DataFrame({"name": ["lattice"], "share_of_total_H": [res.C_L_required_mol_m3 / res.C_target_mol_m3]})
        t = pd.concat([lattice, t], ignore_index=True)
        t["Share of H (%)"] = t["share_of_total_H"] * 100
        st.dataframe(t[["name", "Eb_kJ_mol", "N_T_mol_m3", "Share of H (%)"]], hide_index=True, use_container_width=True,
                     column_config={"name": "Site", "Eb_kJ_mol": st.column_config.NumberColumn("Eb (kJ/mol)", format="%.1f"),
                                    "N_T_mol_m3": st.column_config.NumberColumn("N_T (mol/m³)", format="%.3e"),
                                    "Share of H (%)": st.column_config.NumberColumn(format="%.1f")})
    if res is not None:
        for w in res.warnings:
            st.caption(f"⚠ {w}")
        sample_summary = (
            f"\nTemperature: {temperature_C:g}°C ({temperature_C + 273.15:g} K)"
            f"\nSample: {sample_length_mm:g} × {sample_width_mm:g} × {thick_mm:g} mm"
            f"\nFaces charged: {faces} (broad faces; edges masked)"
            f"\nCharged face area: {charged_area_cm2:.6g} cm²"
            f"\nTotal current: {show(total_current_mA, '.6g')} mA\n")
        st.download_button("Download summary", res.summary() + sample_summary + measurement_summary,
                           file_name=f"H_charging_{material}_{condition}.txt")

    # ---- validation data stored in the JSON
    measured = val.measured_uptake(db, material, condition) if res is not None else None
    if measured:
        st.subheader("Validation: measured H uptake (JSON)")
        st.caption(f"Measured: {measured['electrolyte']}, {measured['i_mA_cm2']} mA/cm², {measured['T_C']} °C, "
                   f"{measured['thickness_mm']} mm specimen, 2 faces. The model curve uses the same conditions "
                   "and the traps of the run above (not your current-density or temperature inputs).")
        days = np.unique(np.concatenate([np.linspace(0.05, max(measured["days"]), 40), measured["days"]]))
        try:
            with st.spinner("Simulating uptake at the measured charging conditions…"):
                curve, plateau, _ = val.uptake_curve(material, condition, run_micro, db=db, options=run_options,
                    i_mA_cm2=measured["i_mA_cm2"], T_K=measured["T_C"] + 273.15,
                    thickness_m=measured["thickness_mm"] * 1e-3, faces=2, days=days, **run_extras)
        except Exception as exc:
            st.error(f"Uptake simulation failed: {exc}")
            curve = None
        if curve is not None:
            model_df = pd.DataFrame({"days": days, "H (wppm)": curve, "series": "model"})
            meas_rows = []
            for name, data in measured["series"].items():
                for d_, m_, s_ in zip(measured["days"], data["mean"], data["sd"]):
                    meas_rows.append({"days": d_, "H (wppm)": m_, "lo": m_ - s_, "hi": m_ + s_,
                                      "series": f"measured {name}"})
            meas_df = pd.DataFrame(meas_rows)
            base = alt.Chart(model_df).mark_line().encode(
                x=alt.X("days:Q", title="Charging time (days)"), y=alt.Y("H (wppm):Q", title="Mean H (wppm)"),
                color=alt.Color("series:N", title=None))
            pts = alt.Chart(meas_df).mark_point(filled=True, size=60).encode(x="days:Q", y="H (wppm):Q",
                                                                            color="series:N")
            bars = alt.Chart(meas_df).mark_rule().encode(x="days:Q", y="lo:Q", y2="hi:Q", color="series:N")
            st.altair_chart(base + bars + pts, use_container_width=True)
            at_days = [float(np.interp(d_, days, curve)) for d_ in measured["days"]]
            table = {"days": measured["days"], "model (wppm)": at_days}
            for name, data in measured["series"].items():
                table[f"measured {name} (wppm)"] = data["mean"]
            st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True,
                         column_config={"model (wppm)": st.column_config.NumberColumn(format="%.1f")})
            meas_plateau = ", ".join(f"{v} wppm ({k})" for k, v in measured["plateau"].items() if v)
            st.caption(f"Model saturation at {measured['i_mA_cm2']} mA/cm²: {plateau:.3g} wppm · "
                       f"measured plateau: {meas_plateau} after ~{measured['plateau_days']} days.")
    if res is not None and res.D_eff_m2_s is not None:
        perm = None
        try:
            prep = prepare_inputs(material, condition, run_micro,
                hcp.ChargingConditions(T_K=temperature_C + 273.15, thickness_m=thick_mm * 1e-3, ppm_target=ppm),
                db=db, options=run_options, **run_extras)
            need = hcp._Need()
            mat_low = hcp.build_material(prep[0], material, need)
            traps_low, _ = hcp.build_traps(prep[0], material, condition, prep[1], need, prep[2])
            D_low = float(hcp.D_eff(1e-6 * res.C_L_required_mol_m3, mat_low, traps_low, temperature_C + 273.15))
            perm = val.permeation_comparison(db, material, temperature_C + 273.15, res.D_eff_m2_s, D_low)
        except Exception:
            perm = None
        if perm:
            st.subheader("Validation: permeation D_eff (JSON)")
            st.caption(f"Model D_eff at the final C_L: {res.D_eff_m2_s:.3g} m²/s · at low C_L "
                       f"(traps empty, like early permeation): {D_low:.3g} m²/s · at {temperature_C:g} °C.")
            st.dataframe(pd.DataFrame(perm), hide_index=True, use_container_width=True,
                         column_config={"D_eff target (m²/s)": st.column_config.NumberColumn(format="%.3g"),
                                        "model / target (at final C_L)": st.column_config.NumberColumn(format="%.3g"),
                                        "model / target (low C_L)": st.column_config.NumberColumn(format="%.3g")})

    # ---- TEM section: always check the overlay before trusting the numbers
    if tem is not None:
        st.subheader("Precipitates from TEM")
        st.caption(f"{tem_img.name} · {show(tem['px_nm'])} nm/px · counting area {show(tem['area_um2'], '.3g')} µm²")
        st.dataframe(pd.DataFrame(tem_rows), hide_index=True, use_container_width=True,
                     column_config={"N_A (/µm²)": st.column_config.NumberColumn(format="%.3g"),
                                    "2a median (nm)": st.column_config.NumberColumn(format="%.2f"),
                                    "2b median (nm)": st.column_config.NumberColumn(format="%.2f"),
                                    "f_v": st.column_config.NumberColumn(format="%.3g"),
                                    "coherency limit (nm)": st.column_config.NumberColumn(format="%.3g")})
        st.caption("2b is blur-limited (an upper bound). Size only suggests coherency; HRTEM decides it.")
        with st.expander("Overlay and script report — check before trusting the numbers"):
            tabs = [k for k in ("overlay", "lines", "scalebar") if tem["images"].get(k)]
            for k, t in zip(tabs, st.tabs([{"overlay": "Detections", "lines": "Dislocation lines",
                                            "scalebar": "Scale-bar check"}[k] for k in tabs])):
                t.image(tem["images"][k], use_column_width=True)
            st.code(tem["summary"], language=None)
