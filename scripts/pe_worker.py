"""Standalone, reproducible Bilby + dynesty worker for SXS-injection HOM bias PE."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import lal
import lalsimulation as lalsim
import bilby

# NumPy 1.x / 2.x safe trapezoid helper
_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
HM_MODELS = {"IMRPhenomXHM"}


def prior_conversion_dict_only(parameters):
    """Unwrap (dict, added_keys) because PriorDict.evaluate_constraints expects a dict."""
    out = bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters(parameters.copy())
    return out[0] if isinstance(out, tuple) else out


def _ip(a, b, psd, freqs, mask):
    return float(4.0 * _trapz(np.real(a[mask] * np.conj(b[mask])) / psd[mask], freqs[mask]))


def load_bundle(project_root: Path):
    b = np.load(project_root / "data" / "verified_sxs_bundle.npz", allow_pickle=False)
    mode_keys = [tuple(map(int, k)) for k in b["mode_keys"]]
    modes_mat = b["modes_uni_si_fid"]
    return {
        "sxs_id": str(b["sxs_id"]),
        "t_uni_si": b["t_uni_si"].astype(float),
        "taper": b["taper"].astype(float),
        "modes": {k: modes_mat[i].astype(np.complex128) for i, k in enumerate(mode_keys)},
        "fiducial_dl_mpc": float(b["fiducial_dl_mpc"]),
        "freqs": b["freqs"].astype(float),
        "psd_aligo": b["psd_aligo"].astype(float),
        "sample_rate_hz": float(b["sample_rate_hz"]),
        "f_min_hz": float(b["f_min_hz"]),
        "f_max_hz": float(b["f_max_hz"]),
    }


def make_sxs_pols_at_t0(bundle, iota_deg, dl_mpc, phi_rad, pol_sign):
    """Build geocenter (hp_fd, hc_fd) with merger peak aligned at t = 0."""
    t_uni = bundle["t_uni_si"]
    taper = bundle["taper"]
    freqs = bundle["freqs"]
    sr = bundle["sample_rate_hz"]
    dt = 1.0 / sr
    n_fft = 2 * (len(freqs) - 1)

    iota_rad = np.deg2rad(float(iota_deg))
    scale = float(pol_sign) * (bundle["fiducial_dl_mpc"] / float(dl_mpc))

    h_c = np.zeros(len(t_uni), dtype=np.complex128)
    for (ell, m), arr in bundle["modes"].items():
        ylm = lal.SpinWeightedSphericalHarmonic(iota_rad, float(phi_rad), -2, ell, m)
        h_c += arr * ylm

    hp_td = h_c.real * scale * taper
    hc_td = -h_c.imag * scale * taper

    buf_p = np.zeros(n_fft, dtype=float)
    buf_c = np.zeros(n_fft, dtype=float)
    buf_p[:len(t_uni)] = hp_td
    buf_c[:len(t_uni)] = hc_td

    # Shift merger peak from t_peak_buf = -t_uni[0] back to t = 0
    t_peak_buf = -float(t_uni[0])
    shift = np.exp(+2j * np.pi * freqs * t_peak_buf)
    hp_fd = np.fft.rfft(buf_p) * dt * shift
    hc_fd = np.fft.rfft(buf_c) * dt * shift
    return {"plus": hp_fd, "cross": hc_fd}


def build_ifos(cfg, bundle, run_spec):
    """Create H1/L1 Bilby InterferometerList containing exact SXS signal (+ optional noise)."""
    freqs = bundle["freqs"]
    psd_aligo = bundle["psd_aligo"]
    sr = bundle["sample_rate_hz"]
    n_fft = 2 * (len(freqs) - 1)
    duration = float(n_fft) / sr
    sky = cfg["sky_params"]
    f_min = float(cfg["f_min_hz"])
    f_max = float(cfg["f_max_hz"])

    start_time = float(sky["geocent_time"] - 0.5 * duration)
    inj_params = {
        "ra": float(sky["ra"]),
        "dec": float(sky["dec"]),
        "psi": float(sky["psi"]),
        "geocent_time": float(sky["geocent_time"]),
    }

    pols_t0 = make_sxs_pols_at_t0(
        bundle,
        iota_deg=run_spec["iota_deg"],
        dl_mpc=run_spec["dL_true_mpc"],
        phi_rad=sky["phi_ref"],
        pol_sign=cfg["polarization_sign"],
    )

    band_mask = (freqs >= f_min) & (freqs <= f_max) & np.isfinite(psd_aligo) & (psd_aligo > 0)
    rng = np.random.default_rng(run_spec["noise_seed"]) if run_spec["noisy"] else None

    ifos = bilby.gw.detector.InterferometerList(["H1", "L1"])
    snr_sq_net = 0.0
    noise_dot_sig = 0.0
    whitened_samples = []

    for ifo in ifos:
        ifo.set_strain_data_from_zero_noise(
            sampling_frequency=sr, duration=duration, start_time=start_time
        )
        assert np.allclose(ifo.strain_data.frequency_array, freqs), "Frequency grid mismatch!"

        ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(
            frequency_array=freqs, psd_array=psd_aligo
        )
        ifo.minimum_frequency = f_min
        ifo.maximum_frequency = f_max

        h_det = np.asarray(ifo.get_detector_response(pols_t0, inj_params), dtype=np.complex128)
        h_det[0] = 0.0
        h_det[-1] = h_det[-1].real
        snr_sq_net += _ip(h_det, h_det, psd_aligo, freqs, band_mask)

        total_fd = h_det.copy()
        if run_spec["noisy"]:
            sigma = 0.5 * np.sqrt(psd_aligo[band_mask] * duration)
            n_re = rng.normal(0.0, sigma)
            n_im = rng.normal(0.0, sigma)
            n_fd = np.zeros_like(freqs, dtype=np.complex128)
            n_fd[band_mask] = n_re + 1j * n_im
            n_fd[0] = 0.0
            n_fd[-1] = n_fd[-1].real
            total_fd += n_fd
            noise_dot_sig += _ip(n_fd, h_det, psd_aligo, freqs, band_mask)
            whitened_samples.append(np.concatenate([n_re / sigma, n_im / sigma]))

        ifo.strain_data.set_from_frequency_domain_strain(
            frequency_domain_strain=total_fd,
            sampling_frequency=sr,
            duration=duration,
            start_time=start_time,
        )
        ifo.minimum_frequency = f_min
        ifo.maximum_frequency = f_max

    rho_net = float(np.sqrt(snr_sq_net))
    diag = {
        "duration": duration,
        "start_time": start_time,
        "rho_net": rho_net,
        "noise_sigma_shift": float(noise_dot_sig / rho_net) if run_spec["noisy"] else 0.0,
        "whitened_noise_std": float(np.std(np.concatenate(whitened_samples))) if whitened_samples else 0.0,
    }
    return ifos, diag


def build_waveform_generator(cfg, bundle, model_name):
    sr = bundle["sample_rate_hz"]
    n_fft = 2 * (len(bundle["freqs"]) - 1)
    duration = float(n_fft) / sr
    return bilby.gw.WaveformGenerator(
        duration=duration,
        sampling_frequency=sr,
        frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
        parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
        waveform_arguments={
            "waveform_approximant": model_name,
            "reference_frequency": float(cfg["f_min_hz"]),
            "minimum_frequency": float(cfg["f_min_hz"]),
            "maximum_frequency": float(cfg["f_max_hz"]),
        },
    )


def build_priors(cfg, model_name):
    p = cfg["priors"]
    sky = cfg["sky_params"]
    tc0 = float(sky["geocent_time"])
    use_phase_marg = model_name not in HM_MODELS

    priors = bilby.core.prior.PriorDict(
        conversion_function=prior_conversion_dict_only
    )
    priors["mass_1"] = bilby.core.prior.Constraint(
        minimum=p["mass_1_min"], maximum=p["mass_1_max"], name="mass_1"
    )
    priors["mass_2"] = bilby.core.prior.Constraint(
        minimum=p["mass_2_min"], maximum=p["mass_2_max"], name="mass_2"
    )
    priors["chirp_mass"] = bilby.core.prior.Uniform(
        minimum=p["chirp_mass_min"], maximum=p["chirp_mass_max"],
        name="chirp_mass", latex_label=r"$\mathcal{M}_c$", unit=r"$M_\odot$",
    )
    priors["mass_ratio"] = bilby.core.prior.Uniform(
        minimum=p["mass_ratio_min"], maximum=p["mass_ratio_max"],
        name="mass_ratio", latex_label=r"$q$",
    )
    priors["chi_1"] = bilby.core.prior.Uniform(
        minimum=-p["chi_abs_max"], maximum=p["chi_abs_max"],
        name="chi_1", latex_label=r"$\chi_1$",
    )
    priors["chi_2"] = bilby.core.prior.Uniform(
        minimum=-p["chi_abs_max"], maximum=p["chi_abs_max"],
        name="chi_2", latex_label=r"$\chi_2$",
    )
    priors["theta_jn"] = bilby.core.prior.Sine(
        name="theta_jn", latex_label=r"$\theta_{JN}$"
    )
    priors["luminosity_distance"] = bilby.core.prior.PowerLaw(
        alpha=2, minimum=p["dL_min_mpc"], maximum=p["dL_max_mpc"],
        name="luminosity_distance", latex_label=r"$d_L$", unit="Mpc",
    )
    priors["geocent_time"] = bilby.core.prior.Uniform(
        minimum=tc0 - p["tc_half_window_s"], maximum=tc0 + p["tc_half_window_s"],
        name="geocent_time", latex_label=r"$t_c$", unit="s",
    )
    priors["ra"] = float(sky["ra"])
    priors["dec"] = float(sky["dec"])
    priors["psi"] = float(sky["psi"])

    # Bilby requires a non-fixed phase prior even when phase_marginalization=True
    priors["phase"] = bilby.core.prior.Uniform(
        minimum=0.0, maximum=2.0 * np.pi,
        name="phase", boundary="periodic", latex_label=r"$\phi$",
    )
    return priors, use_phase_marg


def run_smoke_test(cfg):
    project_root = Path(cfg["project_root"])
    bundle = load_bundle(project_root)
    freqs = bundle["freqs"]
    psd = bundle["psd_aligo"]
    mask = (freqs >= cfg["f_min_hz"]) & (freqs <= cfg["f_max_hz"]) & np.isfinite(psd) & (psd > 0)

    print("=== BILBY END-TO-END SMOKE TEST ===")
    for run in cfg["runs"]:
        if run["label"].startswith((
            "inc0_IMRPhenomXAS",
            "inc60_IMRPhenomXHM",
            "inc60_IMRPhenomXAS_noisy",
            "inc60_IMRPhenomXAS_zn_rho80",
        )):
            ifos, diag = build_ifos(cfg, bundle, run)
            print(
                f"  {run['label']:<34s} | rho_net = {diag['rho_net']:6.3f} (target {run['target_snr']:.1f})"
                + (f" | white_std = {diag['whitened_noise_std']:.3f}, <n|h>/||h|| = {diag['noise_sigma_shift']:+.2f}" if run["noisy"] else "")
            )
            assert abs(diag["rho_net"] - run["target_snr"]) < 0.3

    for model in ("IMRPhenomXAS", "IMRPhenomXHM"):
        priors, pm = build_priors(cfg, model)
        s = priors.sample(3)
        wfg_m = build_waveform_generator(cfg, bundle, model)
        row = {k: float(v[0]) for k, v in s.items()}
        out = wfg_m.frequency_domain_strain(row)
        assert "plus" in out and np.any(np.abs(out["plus"][mask]) > 0)
        print(f"  Prior + WaveformGenerator check ({model}, phase_marg={pm}, phase_fixed={priors['phase'].is_fixed}): PASS")
    print("\nALL SMOKE TESTS PASSED.")


def run_single_pe(cfg, label, npool_override=None, quick=False):
    project_root = Path(cfg["project_root"])
    run_spec = next(r for r in cfg["runs"] if r["label"] == label)
    outdir = project_root / "results" / "bilby" / label
    outdir.mkdir(parents=True, exist_ok=True)
    res_json = outdir / f"{label}_result.json"

    if res_json.exists() and not quick:
        print(f"[SKIP] Found completed result: {res_json}")
        return

    bilby.core.utils.setup_logger(outdir=str(outdir), label=label, log_level="INFO")
    bundle = load_bundle(project_root)
    ifos, diag = build_ifos(cfg, bundle, run_spec)
    wfg = build_waveform_generator(cfg, bundle, run_spec["model"])
    priors, use_phase_marg = build_priors(cfg, run_spec["model"])

    print(
        f"Prepared priors for {label}: phase={priors['phase']!r}, "
        f"is_fixed={priors['phase'].is_fixed}, phase_marg={use_phase_marg}"
    )

    lookup_path = str(project_root / "data" / "bilby_dist_lookup.npz")
    likelihood = bilby.gw.likelihood.GravitationalWaveTransient(
        interferometers=ifos,
        waveform_generator=wfg,
        priors=priors,
        distance_marginalization=True,
        phase_marginalization=use_phase_marg,
        time_marginalization=False,
        distance_marginalization_lookup_table=lookup_path,
    )

    nlive = 150 if quick else int(cfg["sampler"]["nlive"])
    dlogz = 0.5 if quick else float(cfg["sampler"]["dlogz"])
    npool = int(npool_override if npool_override is not None else cfg["sampler"]["npool"])

    meta_out = {
        "run_spec": run_spec,
        "diagnostics": diag,
        "phase_marginalization": use_phase_marg,
        "distance_marginalization": True,
        "nlive": nlive,
        "dlogz": dlogz,
        "npool": npool,
    }
    (outdir / "run_meta.json").write_text(json.dumps(meta_out, indent=2))

    print(
        f"Starting {label} | model={run_spec['model']} | iota={run_spec['iota_deg']:.0f} deg | "
        f"rho={diag['rho_net']:.2f} | noisy={run_spec['noisy']} | phase_marg={use_phase_marg} | "
        f"nlive={nlive}, dlogz={dlogz}, npool={npool}"
    )
    t0 = time.perf_counter()
    bilby.run_sampler(
        likelihood=likelihood,
        priors=priors,
        sampler="dynesty",
        nlive=nlive,
        dlogz=dlogz,
        npool=npool,
        seed=int(run_spec["sampler_seed"]),
        outdir=str(outdir),
        label=label,
        conversion_function=bilby.gw.conversion.generate_all_bbh_parameters,
        save=True,
        result_format="json",
        resume=True,
        check_point_delta_t=120,
        plot=False,
    )
    elapsed = time.perf_counter() - t0
    meta_out["runtime_sec"] = round(elapsed, 2)
    (outdir / "run_meta.json").write_text(json.dumps(meta_out, indent=2))
    print(f"Finished {label} in {elapsed/60.0:.2f} min -> {res_json}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--npool", type=int, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    cfg_data = json.loads(Path(args.config).read_text())
    if args.smoke_test:
        run_smoke_test(cfg_data)
    elif args.label:
        run_single_pe(cfg_data, args.label, npool_override=args.npool, quick=args.quick)
    else:
        raise ValueError("Pass either --smoke-test or --label <name>.")
