"""Readable feature names and family names for tables and figures."""

LABELS = {
    "average_sentence_length": "Avg.\\ sentence length", "avg_mdd": "Avg.\\ MDD", "avg_ndd": "Avg.\\ NDD",
    "std_mdd": "SD MDD", "std_ndd": "SD NDD", "zix_score": "ZIX", "flesch_reading_ease": "Flesch Reading Ease",
    "wiener_sachtext_formel_variants_a": "Wiener Sachtextformel A",
    "wiener_sachtext_formel_variants_b": "Wiener Sachtextformel B",
    "wiener_sachtext_formel_variants_c": "Wiener Sachtextformel C",
    "average_word_length": "Avg.\\ word length", "CTTR": "CTTR", "MTLD": "MTLD",
    "noun_ttr": "Noun TTR", "verb_ttr": "Verb TTR", "unigram_entropy_normalized": "Unigram entropy",
    "bigram_entropy_normalized": "Bigram entropy", "approximate_entropy": "Approximate entropy",
    "sentiment_avg": "Sentiment", "sentiment_std": "Sentiment SD", "start_avg": "Start sentiment",
    "end_avg": "End sentiment", "end_mean_difference": "End--mean difference",
    "active_passive_ratio": "Active--passive ratio", "nominal_style_ratio": "Nominal style ratio",
    "nominal_verb_ratio": "Nominal--verb ratio", "personal_pronoun_ratio": "Personal pronoun ratio",
    "function_word_ratio": "Function word ratio", "past_tense_ratio": "Past-tense ratio",
    "present_tense_ratio": "Present-tense ratio", "adjective_adverb_ratio": "Adj.--adv.\\ ratio",
    "dass_ratio": "\\textit{dass}-ratio", "cefr": "CEFR level",
}

# Plain names for the multi-feature families (identified by one member; the clustering is data-driven)
FAMILY_NAMES = {
    "average_sentence_length": "Sentence length", "flesch_reading_ease": "Readability",
    "CTTR": "Lexical diversity", "nominal_style_ratio": "Nominal style",
    "past_tense_ratio": "Tense", "end_avg": "Sentiment ending",
}


