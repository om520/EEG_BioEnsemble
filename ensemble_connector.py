from collections import Counter
import numpy as np

FRONTAL_CHANNELS = [0, 4, 8, 12]  # FP1-F7, FP1-F3, FP2-F4, FP2-F8
OTHER_CHANNELS   = [i for i in range(18) if i not in FRONTAL_CHANNELS]


def check_artifact_rejection(bio_window, baseline_stats):
    ll_ratio  = bio_window['line_length'] / (baseline_stats['line_length'] + 1e-6)
    rms_ratio = bio_window['rms'] / (baseline_stats['rms'] + 1e-6)
    spec_ent  = bio_window['spectral_entropy']
    kurt      = bio_window['kurtosis']
    gamma_rel = bio_window['rel_high_gamma_power']
    td_rel    = bio_window['rel_theta_delta_power']

    muscle_mask = (gamma_rel > 0.35) & (spec_ent > 0.65) & (ll_ratio > 2.5)
    if np.sum(muscle_mask) >= 4:
        return 'REJECT_MUSCLE', {
            'reason': 'High gamma + high spectral entropy = broadband EMG, not seizure',
            'channels_affected': int(np.sum(muscle_mask)),
        }

    frontal_delta_high = np.mean(td_rel[FRONTAL_CHANNELS]) > 0.70
    frontal_kurt_high  = np.mean(kurt[FRONTAL_CHANNELS]) > 4.0
    other_ch_flat      = np.mean(rms_ratio[OTHER_CHANNELS]) < 1.3
    if frontal_delta_high and frontal_kurt_high and other_ch_flat:
        return 'REJECT_EYEBLINK', {
            'reason': 'High delta+kurtosis confined to frontopolar channels, zero propagation',
            'frontal_kurt': float(np.mean(kurt[FRONTAL_CHANNELS])),
        }

    return 'PASS', None


def match_ictal_signatures(bio_window, baseline_stats):
    ll_ratio  = bio_window['line_length'] / (baseline_stats['line_length'] + 1e-6)
    rms_ratio = bio_window['rms'] / (baseline_stats['rms'] + 1e-6)
    spec_ent  = bio_window['spectral_entropy']
    td_rel    = bio_window['rel_theta_delta_power']
    gamma_rel = bio_window['rel_high_gamma_power']

    # Signature A: High-energy ictal discharge / spike-wave complex (excludes broadband EMG)
    sig_a = (ll_ratio > 2.0) & (rms_ratio > 1.6) & (spec_ent < 0.55) & (gamma_rel < 0.30)
    # Signature B: Hypersynchronous rhythmic slow/theta-delta ictal oscillation
    sig_b = (spec_ent < 0.48) & (td_rel > 0.70) & (ll_ratio > 1.35) & (rms_ratio > 1.3)

    combined = sig_a | sig_b
    channels_with_support = int(np.sum(combined))

    return {
        'spike_wave_channels': int(np.sum(sig_a)),
        'rhythmic_sync_channels': int(np.sum(sig_b)),
        'total_supporting_channels': channels_with_support,
        'support_ratio': channels_with_support / 18.0,
    }


def extract_episode_audit_features(ensemble_prob, model_agreement, contrasts, signature_match, n_biomarkers_total=8):
    """
    Build the fixed-length interpretable feature vector used by both heuristic
    Confidence Index scoring and calibrated logistic/conformal verification.
    """
    A_norm = float(model_agreement) / 3.0

    # Use strong_channels (z-threshold + Cohen's d >= 0.8 + CI check) when available,
    # falling back to significant_channels if an older contrast dict is supplied.
    strong_count = 0
    sig_d_scores = []
    sig_z_scores = []
    for c in contrasts.values():
        ch_mask = c.get('strong_channels', c['significant_channels'])
        n_ch = int(np.sum(ch_mask))
        if n_ch >= 4 and c['reliable']:
            strong_count += 1
            sig_z_scores.append(float(np.mean(np.abs(c['z_scores'][ch_mask]))))
            if 'cohens_d' in c:
                sig_d_scores.append(float(np.mean(np.abs(c['cohens_d'][ch_mask]))))

    # Complementary biomarkers: >= 4 shifting biomarkers indicates full statistical support
    B_stat = min(1.0, strong_count / 4.0)
    S_ictal = min(1.0, signature_match.get('total_supporting_channels', 0) / 4.0)
    B_phys = min(1.0, 0.70 * B_stat + 0.30 * S_ictal)

    mean_z = float(np.mean(sig_z_scores)) if sig_z_scores else 0.0
    mean_d = float(np.mean(sig_d_scores)) if sig_d_scores else 0.0

    return {
        'ensemble_prob': float(ensemble_prob),
        'A_norm': A_norm,
        'strong_count': strong_count,
        'B_stat': B_stat,
        'S_ictal': S_ictal,
        'B_phys': B_phys,
        'mean_z': mean_z,
        'mean_d': mean_d,
        'n_biomarkers_total': n_biomarkers_total,
    }


def compute_confidence_index(
    ensemble_prob,
    model_agreement,
    contrasts,
    artifact_verdict,
    signature_match,
    n_biomarkers_total=8,
    calibrator=None,
):
    if artifact_verdict[0] != 'PASS':
        return {
            'confidence_index': 0.0,
            'status': 'REJECTED',
            'reasoning': f"Artifact detected: {artifact_verdict[0]} — {artifact_verdict[1]['reason']}",
            'artifact_type': artifact_verdict[0],
            'focal_channels': [],
            'reliable': False,
        }

    feats = extract_episode_audit_features(
        ensemble_prob, model_agreement, contrasts, signature_match, n_biomarkers_total
    )

    if calibrator is not None:
        CI, status = calibrator.predict_status(feats)
    else:
        CI = feats['ensemble_prob'] * feats['A_norm'] * feats['B_phys']
        if CI >= 0.45 and feats['A_norm'] >= 0.67 and feats['B_phys'] >= 0.50:
            status = 'CONFIRMED'
        elif CI >= 0.15 and feats['B_phys'] >= 0.25 and feats['A_norm'] >= 0.33:
            status = 'PROBABLE'
        else:
            status = 'REJECTED'

    focal_channels = []
    for c in contrasts.values():
        ch_mask = c.get('strong_channels', c['significant_channels'])
        focal_channels.extend(np.where(ch_mask)[0].tolist())
    most_active = [i for i, cnt in Counter(focal_channels).items() if cnt >= 3]

    sig_ch = signature_match.get('total_supporting_channels', 0)
    if status == 'CONFIRMED':
        reasoning = (
            f"Strong detection: {model_agreement}/3 models (P={ensemble_prob:.2f}), "
            f"{feats['strong_count']}/{n_biomarkers_total} strong biomarkers (d={feats['mean_d']:.2f}), "
            f"{sig_ch}/18 ictal-signature channels."
        )
    elif status == 'PROBABLE':
        reasoning = (
            f"Moderate evidence: {model_agreement}/3 models, "
            f"{feats['strong_count']}/{n_biomarkers_total} strong biomarkers, "
            f"{sig_ch}/18 ictal-signature channels."
        )
    else:
        reasoning = (
            f"Insufficient physiological/neural consensus: CI={CI:.3f}, "
            f"B_phys={feats['B_phys']:.2f}."
        )

    return {
        'confidence_index': round(float(CI), 4),
        'ensemble_prob': round(float(ensemble_prob), 4),
        'model_agreement': f"{model_agreement}/3",
        'biomarker_support': f"{feats['strong_count']}/{n_biomarkers_total}",
        'mean_z_score': round(feats['mean_z'], 2),
        'mean_cohens_d': round(feats['mean_d'], 2),
        'B_phys': round(feats['B_phys'], 4),
        'status': status,
        'reasoning': reasoning,
        'ictal_signature': signature_match,
        'focal_channels': most_active,
        'reliable': all(c['reliable'] for c in contrasts.values()) if contrasts else False,
    }
