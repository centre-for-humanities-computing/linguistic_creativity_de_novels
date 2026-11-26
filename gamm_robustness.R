# Robustness: the same GAMMs as gamm_analyses.ipynb, but with the canon defined at another threshold
# (author mentioned by >= THRESHOLD proxies instead of 20). The threshold n = 20 was chosen because
# canonical texts are most textually distinct there; this checks that the GAMM pattern does not
# depend on that choice. Output: output/gamm_results_n<THRESHOLD>.csv (Holm-adjusted like the main run).

suppressMessages({ library(mgcv); library(dplyr) })

THRESHOLD <- 10
K <- 20

value_vars <- c("flesch_reading_ease", "wiener_sachtext_formel_variants_a",
  "wiener_sachtext_formel_variants_b", "wiener_sachtext_formel_variants_c",
  "zix_score", "MTLD", "CTTR", "average_sentence_length", "average_word_length",
  "unigram_entropy_normalized", "bigram_entropy_normalized",
  "sentiment_avg", "sentiment_std", "start_avg", "end_avg", "end_mean_difference", "approximate_entropy",
  "active_passive_ratio", "nominal_style_ratio", "nominal_verb_ratio",
  "noun_ttr", "verb_ttr", "personal_pronoun_ratio", "function_word_ratio",
  "past_tense_ratio", "present_tense_ratio", "adjective_adverb_ratio",
  "dass_ratio", "avg_ndd", "std_ndd", "avg_mdd", "std_mdd")

# same data preparation as gamm_analyses.ipynb
df <- read.csv("data/sunset_metadata_1119.csv", na.strings = c("", "NA"))
labels <- read.csv("data/canon_labels.csv")
df <- df %>% left_join(labels[, c("filename", "n_proxies")], by = "filename")
df <- df %>% filter(!is.na(std_mdd), word_count_sunset >= 500, text_length >= 500,
                    filename != "kretzer_timpe_1888.txt")
df$author_id <- factor(as.integer(factor(df$gnd)))
df$year_approx <- (df$year_approx - mean(df$year_approx, na.rm = TRUE)) / 100
df$group_ord <- factor(ifelse(df$n_proxies >= THRESHOLD, "TRUE", "FALSE"),
                       levels = c("FALSE", "TRUE"), ordered = TRUE)
contrasts(df$group_ord) <- "contr.treatment"
cat(sprintf("threshold %d: %d canonical texts (%.1f%%), %d canonical authors\n", THRESHOLD,
            sum(df$group_ord == "TRUE"), 100 * mean(df$group_ord == "TRUE"),
            length(unique(df$gnd[df$group_ord == "TRUE"]))))

# same family rule as gamm_analyses.ipynb
choose_family <- function(x) {
  x <- x[!is.na(x)]
  if (all(x == round(x)) && all(x >= 0)) return(nb())
  if (all(x > 0 & x < 1)) return(betar())
  if (all(x >= 0) && any(x == 0)) return(tw())
  if (all(x > 0)) return(Gamma(link = "log"))
  gaussian()
}

rows <- list()
for (v in value_vars) {
  message(v)
  fam <- choose_family(df[[v]])
  f <- as.formula(sprintf("%s ~ group_ord + s(year_approx, k = %d) + s(year_approx, by = group_ord, k = %d) + s(author_id, bs = 're')", v, K, K))
  m <- bam(f, data = df, method = "fREML", family = fam, discrete = TRUE)
  sm <- summary(m)
  pt <- sm$p.table; st <- sm$s.table
  ds <- st[grepl("group_ord", rownames(st)), , drop = FALSE]
  rows[[v]] <- tibble(variable = v, family = paste0(fam$family, " (", fam$link, ")"),
                      b = pt["group_ordTRUE", "Estimate"], p_group = pt["group_ordTRUE", 4],
                      edf_year = st["s(year_approx)", "edf"], p_year = st["s(year_approx)", "p-value"],
                      edf_diff = ds[1, "edf"], p_diff = ds[1, "p-value"])
}
res <- bind_rows(rows) %>%
  mutate(p_group_adj = p.adjust(p_group, "holm"), p_year_adj = p.adjust(p_year, "holm"),
         p_diff_adj = p.adjust(p_diff, "holm"))
write.csv(res, sprintf("output/gamm_results_n%d.csv", THRESHOLD), row.names = FALSE)
print(as.data.frame(res %>% select(variable, b, p_group_adj, edf_diff, p_diff_adj)), digits = 3)
