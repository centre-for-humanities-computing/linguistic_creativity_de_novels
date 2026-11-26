# Standardized canon - non-canon difference per feature, from the saved GAMMs (run gamm_analyses.ipynb
# first). The gap between the two fitted curves (real units, random effects excluded) is averaged over
# the well-covered period and divided by the feature's SD, so all features share one scale.
# 95% intervals from posterior draws of the coefficients. Output: output/gamm_level_effects.csv

suppressMessages({ library(mgcv); library(dplyr) })
set.seed(421)

YEARS   <- 1790:1920
N_DRAWS <- 2000

df <- read.csv("data/sunset_metadata_1119.csv", na.strings = c("", "NA"))
df <- df[!is.na(df$std_mdd) & df$word_count_sunset >= 500 & df$text_length >= 500 &
         df$filename != "kretzer_timpe_1888.txt", ]
yr_mean <- mean(df$year_approx, na.rm = TRUE)

effect <- function(path, v) {
  m <- readRDS(path)
  lv <- levels(m$model$group_ord)
  nd <- expand.grid(year_approx = (YEARS - yr_mean) / 100, group_ord = lv)
  nd$group_ord <- factor(as.character(nd$group_ord), levels = lv, ordered = TRUE)
  contrasts(nd$group_ord) <- "contr.treatment"
  nd$author_id <- m$model$author_id[1]
  X <- predict(m, newdata = nd, type = "lpmatrix", exclude = "s(author_id)")
  B <- rmvn(N_DRAWS, coef(m), vcov(m, unconditional = TRUE))
  mu <- m$family$linkinv(X %*% t(B))
  n <- length(YEARS)
  gap <- colMeans(mu[(n + 1):(2 * n), ] - mu[1:n, ]) / sd(df[[v]], na.rm = TRUE)   # per draw
  tibble(effect = median(gap), lo = quantile(gap, .025), hi = quantile(gap, .975))
}

files <- list.files("output/gamm_models", pattern = "\\.rds$", full.names = TRUE)
out <- bind_rows(lapply(files, function(f) {
  v <- sub("^gamm_(.*)_canon_binary\\.rds$", "\\1", basename(f))
  bind_cols(tibble(variable = v), effect(f, v))
}))
write.csv(out, "output/gamm_level_effects.csv", row.names = FALSE)
print(as.data.frame(out), digits = 2)
