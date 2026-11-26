# Canon - non-canon gap at fixed years, from the saved GAMMs (run gamm_analyses.ipynb first).
# For each feature and year: both fitted curves (real units, random effects excluded) and the gap
# canon - non-canon with a 95% interval from N_DRAWS posterior draws of the coefficients.
# Also the change of each curve between consecutive years (who moves), with 95% intervals.

suppressMessages({ library(mgcv); library(dplyr) })
set.seed(421)

YEARS   <- c(1790, 1820, 1850, 1880, 1900, 1920)
N_DRAWS <- 2000

# same filtering and year scaling as gamm_analyses.ipynb (year_approx is centred and / 100)
df <- read.csv("data/sunset_metadata_1119.csv", na.strings = c("", "NA"))
df <- df[!is.na(df$std_mdd) & df$word_count_sunset >= 500 & df$text_length >= 500 &
         df$filename != "kretzer_timpe_1888.txt", ]
yr_mean <- mean(df$year_approx, na.rm = TRUE)

gaps_for_model <- function(path) {
  m <- readRDS(path)
  lv <- levels(m$model$group_ord)
  nd <- expand.grid(year_approx = (YEARS - yr_mean) / 100, group_ord = lv)
  nd$group_ord <- factor(as.character(nd$group_ord), levels = lv, ordered = TRUE)
  contrasts(nd$group_ord) <- "contr.treatment"
  nd$author_id <- m$model$author_id[1]                  # ignored: random effect excluded

  X <- predict(m, newdata = nd, type = "lpmatrix", exclude = "s(author_id)")
  B <- rmvn(N_DRAWS, coef(m), vcov(m, unconditional = TRUE))
  mu <- m$family$linkinv(X %*% t(B))                    # rows: years x group, cols: draws
  n <- length(YEARS)
  non <- mu[1:n, ]; can <- mu[(n + 1):(2 * n), ]
  q <- function(M, p) apply(M, 1, quantile, p, na.rm = TRUE)

  # change of each curve from the previous year (first year: NA)
  dnon <- rbind(NA, non[-1, ] - non[-n, ]); dcan <- rbind(NA, can[-1, ] - can[-n, ])
  tibble(year = YEARS,
         non = apply(non, 1, median), canon = apply(can, 1, median),
         gap = q(can - non, .5), gap_lo = q(can - non, .025), gap_hi = q(can - non, .975),
         d_non = apply(dnon, 1, median, na.rm = TRUE), d_non_lo = q(dnon, .025), d_non_hi = q(dnon, .975),
         d_can = apply(dcan, 1, median, na.rm = TRUE), d_can_lo = q(dcan, .025), d_can_hi = q(dcan, .975))
}

files <- list.files("output/gamm_models", pattern = "\\.rds$", full.names = TRUE)
out <- bind_rows(lapply(files, function(f) {
  v <- sub("^gamm_(.*)_canon_binary\\.rds$", "\\1", basename(f))
  message(v)
  bind_cols(tibble(variable = v), gaps_for_model(f))
}))
write.csv(out, "output/gamm_gaps.csv", row.names = FALSE)
