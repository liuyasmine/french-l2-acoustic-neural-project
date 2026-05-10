configfile: "config.yaml"

WHISPER_LAYERS = config["whisper"]["layers"]
XLSR_LAYERS = config["xlsr"]["layers"]
PCA_DIMS = config["pca"]["dims"]
DR_METHODS = ["pca", "umap"]
COLOURINGS = ["phoneme", "l1", "gender"]
wildcard_constraints:
    layer=r"\d+",
    dim=r"\d+",
    model=r"whisper|xlsr",
    method=r"pca|umap",
    colour=r"phoneme|l1|gender"

rule all:
    input:
        config["outputs"]["tokens"],
        config["outputs"]["acoustic_features"],
        config["outputs"]["acoustic_norm"],
        config["outputs"]["missing_by_phoneme"],
        config["outputs"]["missing_by_group"],
        config["outputs"]["missing_by_phoneme_group"],
        config["outputs"]["vowel_space_plot"],
        config["outputs"]["acoustic_variability_table"],
        config["outputs"]["acoustic_variability_plot"],
        config["outputs"]["acoustic_distance_table"],
        config["outputs"]["acoustic_distance_heatmap_L1"],
        config["outputs"]["acoustic_distance_heatmap_L2"],
        config["outputs"]["acoustic_dendrogram_L1"],
        expand(config["outputs"]["whisper_pattern"], layer=WHISPER_LAYERS),
        expand(config["outputs"]["whisper_pca_pattern"], layer=WHISPER_LAYERS, dim=PCA_DIMS),
        expand(config["outputs"]["whisper_pca_plot_pattern"], layer=WHISPER_LAYERS),
        expand(config["outputs"]["whisper_variability_table_pattern"], layer=WHISPER_LAYERS),
        expand(config["outputs"]["whisper_variability_plot_pattern"], layer=WHISPER_LAYERS),
        expand(config["outputs"]["whisper_distance_table_pattern"], layer=WHISPER_LAYERS),
        expand(config["outputs"]["whisper_distance_heatmap_pattern"], layer=WHISPER_LAYERS),
        expand(config["outputs"]["whisper_dendrogram_pattern"], layer=WHISPER_LAYERS),
        expand(config["outputs"]["xlsr_pattern"], layer=XLSR_LAYERS),
        expand(config["outputs"]["xlsr_pca_pattern"], layer=XLSR_LAYERS, dim=PCA_DIMS),
        expand(config["outputs"]["xlsr_pca_plot_pattern"], layer=XLSR_LAYERS),
        expand(config["outputs"]["xlsr_variability_table_pattern"], layer=XLSR_LAYERS),
        expand(config["outputs"]["xlsr_variability_plot_pattern"], layer=XLSR_LAYERS),
        expand(config["outputs"]["xlsr_distance_table_pattern"], layer=XLSR_LAYERS),
        expand(config["outputs"]["xlsr_distance_heatmap_pattern"], layer=XLSR_LAYERS),
        expand(config["outputs"]["xlsr_dendrogram_pattern"], layer=XLSR_LAYERS),
        config["outputs"]["acoustic_descriptive_stats"],
        config["outputs"]["acoustic_f1_variance_decomposition"],
        config["outputs"]["acoustic_vowel_chart_ellipses"],
        config["outputs"]["acoustic_boxplot_F1"],
        config["outputs"]["acoustic_boxplot_F2"],
        config["outputs"]["acoustic_intraspeaker_variability_plot"],
        expand(config["outputs"]["whisper_umap_pattern"], layer=WHISPER_LAYERS),
        expand(config["outputs"]["xlsr_umap_pattern"], layer=XLSR_LAYERS),
        expand(config["outputs"]["neural_plot_pattern"], model=["whisper"], layer=WHISPER_LAYERS, method=DR_METHODS, colour=COLOURINGS),
        expand(config["outputs"]["neural_plot_pattern"], model=["xlsr"], layer=XLSR_LAYERS, method=DR_METHODS, colour=COLOURINGS),
        config["outputs"]["neural_descriptive_metrics"],
        config["outputs"]["rsm_mantel_correlations"],
        config["outputs"]["acoustic_l1_l2_tests"],
        config["outputs"]["acoustic_gender_tests"],
        config["outputs"]["neural_l1_l2_permutation_tests"],
        config["outputs"]["interphoneme_distance_matrices"],
        config["outputs"]["interphoneme_distance_mantel"],
        config["outputs"]["interphoneme_bootstrap_ci"],
        config["outputs"]["phoneme_classifier_summary"],
        config["outputs"]["phoneme_classifier_per_class_f1"],
        config["outputs"]["phoneme_classifier_predictions"],
        config["outputs"]["phoneme_classifier_mcnemar"],
        expand(config["outputs"]["confusion_matrix_pattern"], representation=[
        "acoustic",
        "whisper_layer6",
        "whisper_layer20",
        "xlsr_layer3",
        "xlsr_layer9",
        "xlsr_layer18"]),


rule parse_corpus:
    input:
        raw_dir=config["paths"]["raw_dir"],
        metadata=config["paths"]["metadata"]
    output:
        tokens=config["outputs"]["tokens"]
    script:
        "src/parse_corpus.py"


rule extract_acoustics:
    input:
        tokens=config["outputs"]["tokens"]
    output:
        acoustic=config["outputs"]["acoustic_features"]
    params:
        max_formant_female=config["acoustics"]["max_formant_female"],
        max_formant_male=config["acoustics"]["max_formant_male"],
        n_formants=config["acoustics"]["n_formants"],
        long_vowel_threshold_ms=config["acoustics"]["long_vowel_threshold_ms"],
        pitch_floor=config["acoustics"]["pitch_floor"],
        pitch_ceiling=config["acoustics"]["pitch_ceiling"]
    script:
        "src/extract_acoustics.py"


rule analyse_acoustic_missing:
    input:
        acoustic=config["outputs"]["acoustic_features"]
    output:
        by_phoneme=config["outputs"]["missing_by_phoneme"],
        by_group=config["outputs"]["missing_by_group"],
        by_phoneme_group=config["outputs"]["missing_by_phoneme_group"]
    script:
        "src/analyse_acoustic_missing.py"


rule normalise_acoustics:
    input:
        acoustic=config["outputs"]["acoustic_features"]
    output:
        acoustic_norm=config["outputs"]["acoustic_norm"]
    script:
        "src/normalise_acoustics.py"


rule plot_vowel_space:
    input:
        acoustic_norm=config["outputs"]["acoustic_norm"]
    output:
        figure=config["outputs"]["vowel_space_plot"]
    script:
        "src/plot_vowel_space.py"


rule analyse_acoustic_variability:
    input:
        acoustic_norm=config["outputs"]["acoustic_norm"]
    output:
        table=config["outputs"]["acoustic_variability_table"],
        figure=config["outputs"]["acoustic_variability_plot"]
    script:
        "src/analyse_acoustic_variability.py"


rule analyse_acoustic_distances:
    input:
        acoustic_norm=config["outputs"]["acoustic_norm"]
    output:
        table=config["outputs"]["acoustic_distance_table"],
        heatmap_L1=config["outputs"]["acoustic_distance_heatmap_L1"],
        heatmap_L2=config["outputs"]["acoustic_distance_heatmap_L2"]
    script:
        "src/analyse_acoustic_distances.py"

rule analyse_acoustic_hierarchy:
    input:
        distance_table=config["outputs"]["acoustic_distance_table"]
    output:
        dendrogram_L1=config["outputs"]["acoustic_dendrogram_L1"],
        dendrogram_L2=config["outputs"]["acoustic_dendrogram_L2"]
    script:
        "src/analyse_acoustic_hierarchy.py"

rule extract_neural_whisper:
    input:
        tokens=config["outputs"]["tokens"]
    output:
        npz=config["outputs"]["whisper_pattern"]
    params:
        model_name=config["whisper"]["model_name"],
        layer=lambda wildcards: int(wildcards.layer),
        sampling_rate=config["whisper"]["sampling_rate"],
        max_audio_seconds=config["whisper"]["max_audio_seconds"]
    script:
        "src/extract_neural_whisper.py"


rule pca_whisper:
    input:
        npz=config["outputs"]["whisper_pattern"]
    output:
        pca_npz=config["outputs"]["whisper_pca_pattern"]
    params:
        dim=lambda wildcards: int(wildcards.dim),
        random_state=config["pca"]["random_state"]
    script:
        "src/pca_whisper.py"

rule plot_whisper_pca:
    input:
        pca_npz=lambda wildcards: config["outputs"]["whisper_pca_pattern"].format(
            layer=wildcards.layer,
            dim=2
        ),
        tokens=config["outputs"]["tokens"]
    output:
        figure=config["outputs"]["whisper_pca_plot_pattern"]
    script:
        "src/plot_whisper_pca.py"

rule analyse_whisper_variability:
    input:
        pca_npz=lambda wildcards: config["outputs"]["whisper_pca_pattern"].format(
            layer=wildcards.layer,
            dim=50
        ),
        tokens=config["outputs"]["tokens"]
    output:
        table=config["outputs"]["whisper_variability_table_pattern"],
        figure=config["outputs"]["whisper_variability_plot_pattern"]
    script:
        "src/analyse_whisper_variability.py"

rule analyse_whisper_distances:
    input:
        pca_npz=lambda wildcards: config["outputs"]["whisper_pca_pattern"].format(
            layer=wildcards.layer,
            dim=50
        ),
        tokens=config["outputs"]["tokens"]
    output:
        table=config["outputs"]["whisper_distance_table_pattern"],
        heatmap=config["outputs"]["whisper_distance_heatmap_pattern"]
    script:
        "src/analyse_whisper_distances.py"

rule analyse_whisper_hierarchy:
    input:
        distance_table=config["outputs"]["whisper_distance_table_pattern"]
    output:
        dendrogram=config["outputs"]["whisper_dendrogram_pattern"]
    script:
        "src/analyse_whisper_hierarchy.py"

rule extract_neural_xlsr:
    input:
        tokens=config["outputs"]["tokens"]
    output:
        npz=config["outputs"]["xlsr_pattern"]
    params:
        model_name=config["xlsr"]["model_name"],
        layer=lambda wildcards: int(wildcards.layer),
        sampling_rate=config["xlsr"]["sampling_rate"]
    script:
        "src/extract_neural_xlsr.py"

rule pca_xlsr:
    input:
        npz=config["outputs"]["xlsr_pattern"]
    output:
        pca_npz=config["outputs"]["xlsr_pca_pattern"]
    params:
        dim=lambda wildcards: int(wildcards.dim),
        random_state=config["pca"]["random_state"]
    script:
        "src/pca_xlsr.py"

rule plot_xlsr_pca:
    input:
        pca_npz=lambda wildcards: config["outputs"]["xlsr_pca_pattern"].format(
            layer=wildcards.layer,
            dim=2
        ),
        tokens=config["outputs"]["tokens"]
    output:
        figure=config["outputs"]["xlsr_pca_plot_pattern"]
    script:
        "src/plot_xlsr_pca.py"


rule analyse_xlsr_variability:
    input:
        pca_npz=lambda wildcards: config["outputs"]["xlsr_pca_pattern"].format(
            layer=wildcards.layer,
            dim=50
        ),
        tokens=config["outputs"]["tokens"]
    output:
        table=config["outputs"]["xlsr_variability_table_pattern"],
        figure=config["outputs"]["xlsr_variability_plot_pattern"]
    script:
        "src/analyse_xlsr_variability.py"


rule analyse_xlsr_distances:
    input:
        pca_npz=lambda wildcards: config["outputs"]["xlsr_pca_pattern"].format(
            layer=wildcards.layer,
            dim=50
        ),
        tokens=config["outputs"]["tokens"]
    output:
        table=config["outputs"]["xlsr_distance_table_pattern"],
        heatmap=config["outputs"]["xlsr_distance_heatmap_pattern"]
    script:
        "src/analyse_xlsr_distances.py"


rule analyse_xlsr_hierarchy:
    input:
        distance_table=config["outputs"]["xlsr_distance_table_pattern"]
    output:
        dendrogram=config["outputs"]["xlsr_dendrogram_pattern"]
    script:
        "src/analyse_xlsr_hierarchy.py"

rule analyse_acoustic_descriptives:
    input:
        acoustic_norm=config["outputs"]["acoustic_norm"]
    output:
        stats=config["outputs"]["acoustic_descriptive_stats"],
        variance=config["outputs"]["acoustic_f1_variance_decomposition"],
        vowel_chart=config["outputs"]["acoustic_vowel_chart_ellipses"],
        boxplot_f1=config["outputs"]["acoustic_boxplot_F1"],
        boxplot_f2=config["outputs"]["acoustic_boxplot_F2"],
        intra_plot=config["outputs"]["acoustic_intraspeaker_variability_plot"]
    script:
        "src/analyse_acoustic_descriptives.py"

rule umap_whisper:
    input:
        npz=config["outputs"]["whisper_pattern"]
    output:
        umap_npz=config["outputs"]["whisper_umap_pattern"]
    params:
        n_neighbors=config["umap"]["n_neighbors"],
        min_dist=config["umap"]["min_dist"],
        random_state=config["umap"]["random_state"]
    script:
        "src/umap_neural.py"


rule umap_xlsr:
    input:
        npz=config["outputs"]["xlsr_pattern"]
    output:
        umap_npz=config["outputs"]["xlsr_umap_pattern"]
    params:
        n_neighbors=config["umap"]["n_neighbors"],
        min_dist=config["umap"]["min_dist"],
        random_state=config["umap"]["random_state"]
    script:
        "src/umap_neural.py"

rule plot_neural_2d:
    input:
        tokens=config["outputs"]["tokens"],
        embedding=lambda wildcards: (
            config["outputs"][f"{wildcards.model}_pca_pattern"].format(
                layer=wildcards.layer,
                dim=2
            )
            if wildcards.method == "pca"
            else config["outputs"][f"{wildcards.model}_umap_pattern"].format(
                layer=wildcards.layer
            )
        )
    output:
        figure=config["outputs"]["neural_plot_pattern"]
    script:
        "src/plot_neural_2d.py"

rule analyse_neural_descriptives:
    input:
        tokens=config["outputs"]["tokens"],
        whisper_pca2=expand(
            config["outputs"]["whisper_pca_pattern"],
            layer=WHISPER_LAYERS,
            dim=[2]
        ),
        whisper_umap2=expand(
            config["outputs"]["whisper_umap_pattern"],
            layer=WHISPER_LAYERS
        ),
        xlsr_pca2=expand(
            config["outputs"]["xlsr_pca_pattern"],
            layer=XLSR_LAYERS,
            dim=[2]
        ),
        xlsr_umap2=expand(
            config["outputs"]["xlsr_umap_pattern"],
            layer=XLSR_LAYERS
        ),
        whisper_pca50=expand(
            config["outputs"]["whisper_pca_pattern"],
            layer=WHISPER_LAYERS,
            dim=[50]
        ),
        xlsr_pca50=expand(
            config["outputs"]["xlsr_pca_pattern"],
            layer=XLSR_LAYERS,
            dim=[50]
        )
    output:
        metrics=config["outputs"]["neural_descriptive_metrics"]
    params:
        random_state=config["pca"]["random_state"],
        n_pairs=50000
    script:
        "src/analyse_neural_descriptives.py"

rule compare_representations_rsm:
    input:
        acoustic_norm=config["outputs"]["acoustic_norm"],
        whisper_layer6="features/whisper/features_whisper_layer6_pca50.npz",
        whisper_layer20="features/whisper/features_whisper_layer20_pca50.npz",
        xlsr_layer3="features/xlsr/features_xlsr_layer3_pca50.npz",
        xlsr_layer9="features/xlsr/features_xlsr_layer9_pca50.npz",
        xlsr_layer18="features/xlsr/features_xlsr_layer18_pca50.npz"
    output:
        table=config["outputs"]["rsm_mantel_correlations"]
    params:
        max_tokens_per_phoneme=config["rsm"]["max_tokens_per_phoneme"],
        random_state=config["rsm"]["random_state"],
        n_permutations=config["rsm"]["n_permutations"]
    script:
        "src/compare_representations_rsm.py"

rule run_group_comparisons:
    input:
        acoustic_norm=config["outputs"]["acoustic_norm"],
        whisper_layer6="features/whisper/features_whisper_layer6_pca50.npz",
        whisper_layer20="features/whisper/features_whisper_layer20_pca50.npz",
        xlsr_layer3="features/xlsr/features_xlsr_layer3_pca50.npz",
        xlsr_layer9="features/xlsr/features_xlsr_layer9_pca50.npz",
        xlsr_layer18="features/xlsr/features_xlsr_layer18_pca50.npz"
    output:
        acoustic_l1_l2=config["outputs"]["acoustic_l1_l2_tests"],
        gender=config["outputs"]["acoustic_gender_tests"],
        neural_l1_l2=config["outputs"]["neural_l1_l2_permutation_tests"]
    params:
        alpha=config["stats"]["alpha"],
        n_permutations=config["stats"]["n_permutations"],
        random_state=config["stats"]["random_state"],
        min_tokens_per_group=config["stats"]["min_tokens_per_group"]
    script:
        "src/run_group_comparisons.py"

rule analyse_interphoneme_distances_and_classification:
    input:
        acoustic_norm=config["outputs"]["acoustic_norm"],
        whisper_layer6="features/whisper/features_whisper_layer6_pca50.npz",
        whisper_layer20="features/whisper/features_whisper_layer20_pca50.npz",
        xlsr_layer3="features/xlsr/features_xlsr_layer3_pca50.npz",
        xlsr_layer9="features/xlsr/features_xlsr_layer9_pca50.npz",
        xlsr_layer18="features/xlsr/features_xlsr_layer18_pca50.npz"
    output:
        distances=config["outputs"]["interphoneme_distance_matrices"],
        mantel=config["outputs"]["interphoneme_distance_mantel"],
        bootstrap=config["outputs"]["interphoneme_bootstrap_ci"],
        classifier_summary=config["outputs"]["phoneme_classifier_summary"],
        per_class_f1=config["outputs"]["phoneme_classifier_per_class_f1"],
        predictions=config["outputs"]["phoneme_classifier_predictions"],
        mcnemar=config["outputs"]["phoneme_classifier_mcnemar"],
        confusion_acoustic=config["outputs"]["confusion_matrix_pattern"].format(representation="acoustic"),
        confusion_whisper_layer6=config["outputs"]["confusion_matrix_pattern"].format(representation="whisper_layer6"),
        confusion_whisper_layer20=config["outputs"]["confusion_matrix_pattern"].format(representation="whisper_layer20"),
        confusion_xlsr_layer3=config["outputs"]["confusion_matrix_pattern"].format(representation="xlsr_layer3"),
        confusion_xlsr_layer9=config["outputs"]["confusion_matrix_pattern"].format(representation="xlsr_layer9"),
        confusion_xlsr_layer18=config["outputs"]["confusion_matrix_pattern"].format(representation="xlsr_layer18")
    params:
        min_tokens_per_phoneme=config["interphoneme"]["min_tokens_per_phoneme"],
        bootstrap_iterations=config["interphoneme"]["bootstrap_iterations"],
        random_state=config["interphoneme"]["random_state"],
        selected_pairs=config["interphoneme"]["selected_pairs"]
    script:
        "src/analyse_interphoneme_distances_and_classification.py"

rule run_lme_models:
    input:
        acoustic_norm=config["outputs"]["acoustic_norm"],
        whisper_layer6="features/whisper/features_whisper_layer6_pca5.npz",
        whisper_layer20="features/whisper/features_whisper_layer20_pca5.npz",
        xlsr_layer3="features/xlsr/features_xlsr_layer3_pca5.npz",
        xlsr_layer9="features/xlsr/features_xlsr_layer9_pca5.npz",
        xlsr_layer18="features/xlsr/features_xlsr_layer18_pca5.npz"
    output:
        model_summary=config["outputs"]["lme_model_summary"],
        question_results=config["outputs"]["lme_question_results"]
    params:
        target_phoneme=config.get("lme", {}).get("target_phoneme", "a")
    script:
        "src/run_lme_models.py"

rule run_rope_analysis:
    input:
        acoustic_raw=config["outputs"]["acoustic_features"],
        acoustic_l1_l2=config["outputs"]["acoustic_l1_l2_tests"],
        neural_l1_l2=config["outputs"]["neural_l1_l2_permutation_tests"],
        whisper_layer6="features/whisper/features_whisper_layer6_pca50.npz",
        whisper_layer20="features/whisper/features_whisper_layer20_pca50.npz",
        xlsr_layer3="features/xlsr/features_xlsr_layer3_pca50.npz",
        xlsr_layer9="features/xlsr/features_xlsr_layer9_pca50.npz",
        xlsr_layer18="features/xlsr/features_xlsr_layer18_pca50.npz"
    output:
        acoustic=config["outputs"]["rope_acoustic_contrasts"],
        neural=config["outputs"]["rope_neural_contrasts"],
        summary=config["outputs"]["rope_summary"],
        forest_f1=config["outputs"]["forest_acoustic_F1_rope"],
        forest_f2=config["outputs"]["forest_acoustic_F2_rope"],
        forest_neural=config["outputs"]["forest_neural_rope"]
    params:
        bootstrap_iterations=config["rope"]["bootstrap_iterations"],
        random_state=config["rope"]["random_state"],
        acoustic_rope_hz=config["rope"]["acoustic_rope_hz"],
        min_tokens_per_group=config["rope"]["min_tokens_per_group"]
    script:
        "src/run_rope_analysis.py"

rule run_hierarchical_clustering:
    input:
        acoustic_norm=config["outputs"]["acoustic_norm"],
        acoustic_raw=config["outputs"]["acoustic_features"],
        whisper_layer6="features/whisper/features_whisper_layer6_pca50.npz",
        whisper_layer20="features/whisper/features_whisper_layer20_pca50.npz",
        xlsr_layer3="features/xlsr/features_xlsr_layer3_pca50.npz",
        xlsr_layer9="features/xlsr/features_xlsr_layer9_pca50.npz",
        xlsr_layer18="features/xlsr/features_xlsr_layer18_pca50.npz"
    output:
        vowels_ari=config["outputs"]["clustering_vowels_ari"],
        vowel_assignments=config["outputs"]["clustering_vowel_assignments"],
        cv_ari=config["outputs"]["clustering_cv_boundary_ari"],
        cv_assignments=config["outputs"]["clustering_cv_assignments"],
        speakers_ari=config["outputs"]["clustering_speakers_ari"],
        speaker_assignments=config["outputs"]["clustering_speaker_assignments"],
        vowel_acoustic=config["outputs"]["clustering_vowel_dendrogram_pattern"].format(representation="acoustic"),
        vowel_whisper_layer6=config["outputs"]["clustering_vowel_dendrogram_pattern"].format(representation="whisper_layer6"),
        vowel_whisper_layer20=config["outputs"]["clustering_vowel_dendrogram_pattern"].format(representation="whisper_layer20"),
        vowel_xlsr_layer3=config["outputs"]["clustering_vowel_dendrogram_pattern"].format(representation="xlsr_layer3"),
        vowel_xlsr_layer9=config["outputs"]["clustering_vowel_dendrogram_pattern"].format(representation="xlsr_layer9"),
        vowel_xlsr_layer18=config["outputs"]["clustering_vowel_dendrogram_pattern"].format(representation="xlsr_layer18"),
        speaker_acoustic=config["outputs"]["clustering_speaker_dendrogram_pattern"].format(representation="acoustic"),
        speaker_whisper_layer6=config["outputs"]["clustering_speaker_dendrogram_pattern"].format(representation="whisper_layer6"),
        speaker_xlsr_layer18=config["outputs"]["clustering_speaker_dendrogram_pattern"].format(representation="xlsr_layer18")
    params:
        min_tokens_per_phoneme=config["clustering"]["min_tokens_per_phoneme"],
        oral_vowels=config["clustering"]["oral_vowels"],
        consonants=config["clustering"]["consonants"]
    script:
        "src/run_hierarchical_clustering.py"