from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2


def load_neural_pc(tokens, npz_path, representation_name):
    """
    Load PCA-5 neural representation and merge PC1-PC5 into token dataframe.
    """
    data = np.load(npz_path, allow_pickle=True)
    X = data["X"]

    if len(tokens) != X.shape[0]:
        raise ValueError(
            f"{representation_name}: tokens rows = {len(tokens)}, "
            f"neural rows = {X.shape[0]}"
        )

    df = tokens.copy()

    for i in range(min(5, X.shape[1])):
        df[f"PC{i + 1}"] = X[:, i]

    df["representation"] = representation_name

    return df


def prepare_common_columns(df):
    """
    Create numeric coding for L2 and male.

    L2 = 1 for L2 speakers, 0 for L1 speakers.
    Male = 1 for male speakers, 0 for female speakers.
    """
    df = df.copy()

    df["L2"] = (df["L1_status"] == "L2").astype(int)
    df["Male"] = (df["gender"] == "m").astype(int)
    df["L2_Male"] = df["L2"] * df["Male"]

    return df


def fit_mixedlm(formula, df, group_col="speaker_id"):
    """
    Fit a random-intercept mixed-effects model using ML, not REML.
    """
    model = smf.mixedlm(
        formula=formula,
        data=df,
        groups=df[group_col],
    )

    result = model.fit(
        reml=False,
        method="lbfgs",
        maxiter=500,
        disp=False,
    )

    return result


def variance_components(result):
    """
    Extract random speaker variance and residual variance.
    """
    try:
        speaker_var = float(result.cov_re.iloc[0, 0])
    except Exception:
        speaker_var = np.nan

    residual_var = float(result.scale)

    return speaker_var, residual_var


def compute_icc(result):
    """
    ICC = speaker variance / (speaker variance + residual variance)
    """
    speaker_var, residual_var = variance_components(result)

    denominator = speaker_var + residual_var

    if denominator <= 0 or np.isnan(denominator):
        return np.nan

    return speaker_var / denominator


def marginal_conditional_r2(result):
    """
    Approximate Nakagawa-style marginal and conditional R².

    marginal R²:
        variance explained by fixed effects / total variance

    conditional R²:
        variance explained by fixed + random effects / total variance
    """
    fitted_fixed = np.asarray(result.model.exog @ result.fe_params)

    fixed_var = float(np.var(fitted_fixed, ddof=1))

    speaker_var, residual_var = variance_components(result)

    total = fixed_var + speaker_var + residual_var

    if total <= 0 or np.isnan(total):
        return np.nan, np.nan

    marginal = fixed_var / total
    conditional = (fixed_var + speaker_var) / total

    return marginal, conditional


def lrt(full_result, reduced_result):
    """
    Likelihood-ratio test for nested ML-fitted mixed models.
    """
    lr_stat = 2 * (full_result.llf - reduced_result.llf)
    df_diff = full_result.df_modelwc - reduced_result.df_modelwc

    if df_diff <= 0:
        return np.nan, np.nan

    p_value = chi2.sf(lr_stat, df_diff)

    return float(lr_stat), float(p_value)


def extract_term(result, term):
    """
    Extract estimate and p-value for one fixed-effect term.
    """
    if term not in result.params.index:
        return np.nan, np.nan

    estimate = float(result.params[term])
    p_value = float(result.pvalues[term])

    return estimate, p_value


def fit_model_set(df, response, representation, phoneme_label, response_label):
    """
    Fit null, main-effects, full interaction model.

    Null:
        response ~ 1 + (1 | speaker)

    Main:
        response ~ L2 + Male + (1 | speaker)

    Full:
        response ~ L2 + Male + L2:Male + (1 | speaker)
    """
    data = df.dropna(
        subset=[
            response,
            "speaker_id",
            "L2",
            "Male",
            "L2_Male",
        ]
    ).copy()

    if len(data) < 30 or data["speaker_id"].nunique() < 4:
        return []

    results = []

    formulas = {
        "null": f"{response} ~ 1",
        "main_effects": f"{response} ~ L2 + Male",
        "full_interaction": f"{response} ~ L2 + Male + L2:Male",
    }

    fitted = {}

    for model_name, formula in formulas.items():
        try:
            fitted[model_name] = fit_mixedlm(formula, data)
        except Exception as error:
            results.append({
                "representation": representation,
                "phoneme_label": phoneme_label,
                "response": response_label,
                "model": model_name,
                "n_tokens": len(data),
                "n_speakers": data["speaker_id"].nunique(),
                "fit_status": f"failed: {error}",
            })

    for model_name, result in fitted.items():
        icc = compute_icc(result)
        marginal_r2, conditional_r2 = marginal_conditional_r2(result)

        l2_est, l2_p = extract_term(result, "L2")
        male_est, male_p = extract_term(result, "Male")
        interaction_est, interaction_p = extract_term(result, "L2:Male")

        lrt_vs_null_stat = np.nan
        lrt_vs_null_p = np.nan
        lrt_vs_main_stat = np.nan
        lrt_vs_main_p = np.nan

        if model_name == "main_effects" and "null" in fitted:
            lrt_vs_null_stat, lrt_vs_null_p = lrt(result, fitted["null"])

        if model_name == "full_interaction" and "main_effects" in fitted:
            lrt_vs_main_stat, lrt_vs_main_p = lrt(result, fitted["main_effects"])

        results.append({
            "representation": representation,
            "phoneme_label": phoneme_label,
            "response": response_label,
            "model": model_name,
            "n_tokens": len(data),
            "n_speakers": data["speaker_id"].nunique(),
            "fit_status": "ok",
            "aic": float(result.aic),
            "bic": float(result.bic),
            "log_likelihood": float(result.llf),
            "icc": icc,
            "marginal_r2": marginal_r2,
            "conditional_r2": conditional_r2,
            "L2_estimate": l2_est,
            "L2_p": l2_p,
            "Male_estimate": male_est,
            "Male_p": male_p,
            "L2_Male_estimate": interaction_est,
            "L2_Male_p": interaction_p,
            "lrt_vs_null_stat": lrt_vs_null_stat,
            "lrt_vs_null_p": lrt_vs_null_p,
            "lrt_vs_main_stat": lrt_vs_main_stat,
            "lrt_vs_main_p": lrt_vs_main_p,
        })

    return results


def build_question_results(summary, target_phoneme):
    """
    Extract compact answers for Q8-Q10.
    """
    rows = []

    # Q8: ICC for acoustic F1 /a/ and Whisper PC1 /a/
    q8_sources = [
        ("acoustic_F1", "acoustic", "F1_mid_lobanov"),
        ("whisper_layer6_PC1", "whisper_layer6", "PC1"),
        ("whisper_layer20_PC1", "whisper_layer20", "PC1"),
    ]

    for label, representation, response in q8_sources:
        sub = summary[
            (summary["representation"] == representation)
            & (summary["phoneme_label"] == target_phoneme)
            & (summary["response"] == response)
            & (summary["model"] == "null")
            & (summary["fit_status"] == "ok")
        ]

        if len(sub):
            rows.append({
                "question": "Q8_ICC",
                "item": label,
                "value": float(sub["icc"].iloc[0]),
                "detail": f"ICC from null model for /{target_phoneme}/",
            })

    # Q9: L1 × Gender interaction in full model
    q9_sources = [
        ("acoustic_F1_interaction", "acoustic", "F1_mid_lobanov"),
        ("acoustic_F2_interaction", "acoustic", "F2_mid_lobanov"),
        ("whisper_layer6_PC1_interaction", "whisper_layer6", "PC1"),
        ("whisper_layer20_PC1_interaction", "whisper_layer20", "PC1"),
    ]

    for label, representation, response in q9_sources:
        sub = summary[
            (summary["representation"] == representation)
            & (summary["phoneme_label"] == target_phoneme)
            & (summary["response"] == response)
            & (summary["model"] == "full_interaction")
            & (summary["fit_status"] == "ok")
        ]

        if len(sub):
            rows.append({
                "question": "Q9_L1_gender_interaction",
                "item": label,
                "value": float(sub["L2_Male_p"].iloc[0]),
                "detail": f"L2:Male p-value for /{target_phoneme}/",
            })

    # Q10: highest marginal R² for L1/L2 fixed effect
    sub = summary[
        (summary["phoneme_label"] == target_phoneme)
        & (summary["model"] == "main_effects")
        & (summary["fit_status"] == "ok")
    ].copy()

    if len(sub):
        sub = sub.sort_values("marginal_r2", ascending=False)

        for _, row in sub.iterrows():
            rows.append({
                "question": "Q10_marginal_R2",
                "item": f"{row['representation']}:{row['response']}",
                "value": float(row["marginal_r2"]),
                "detail": f"Marginal R2 for main-effects model on /{target_phoneme}/",
            })

    return pd.DataFrame(rows)


def main():
    acoustic_path = Path(snakemake.input.acoustic_norm)
    output_summary = Path(snakemake.output.model_summary)
    output_questions = Path(snakemake.output.question_results)

    target_phoneme = str(snakemake.params.target_phoneme)

    output_summary.parent.mkdir(parents=True, exist_ok=True)
    output_questions.parent.mkdir(parents=True, exist_ok=True)

    tokens = pd.read_csv(acoustic_path).reset_index(drop=True)
    tokens = prepare_common_columns(tokens)

    # Keep the target phoneme for the specific questions.
    target = tokens[tokens["phoneme_label"] == target_phoneme].copy()

    all_rows = []

    # Acoustic F1/F2 models for /a/
    all_rows += fit_model_set(
        df=target,
        response="F1_mid_lobanov",
        representation="acoustic",
        phoneme_label=target_phoneme,
        response_label="F1_mid_lobanov",
    )

    all_rows += fit_model_set(
        df=target,
        response="F2_mid_lobanov",
        representation="acoustic",
        phoneme_label=target_phoneme,
        response_label="F2_mid_lobanov",
    )

    neural_inputs = {
        "whisper_layer6": snakemake.input.whisper_layer6,
        "whisper_layer20": snakemake.input.whisper_layer20,
        "xlsr_layer3": snakemake.input.xlsr_layer3,
        "xlsr_layer9": snakemake.input.xlsr_layer9,
        "xlsr_layer18": snakemake.input.xlsr_layer18,
    }

    for representation, path in neural_inputs.items():
        neural_df = load_neural_pc(tokens, path, representation)
        neural_df = prepare_common_columns(neural_df)
        neural_target = neural_df[
            neural_df["phoneme_label"] == target_phoneme
        ].copy()

        for pc in ["PC1", "PC2", "PC3", "PC4", "PC5"]:
            all_rows += fit_model_set(
                df=neural_target,
                response=pc,
                representation=representation,
                phoneme_label=target_phoneme,
                response_label=pc,
            )

    summary = pd.DataFrame(all_rows)

    questions = build_question_results(
        summary=summary,
        target_phoneme=target_phoneme,
    )

    summary.to_csv(output_summary, index=False)
    questions.to_csv(output_questions, index=False)

    print(f"Saved LME model summary to {output_summary}")
    print(f"Saved LME question results to {output_questions}")


if __name__ == "__main__":
    main()