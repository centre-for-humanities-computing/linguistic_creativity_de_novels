# First-mover test on the saved GAMMs (run gamm_analyses.ipynb first).
#
# Idea: if the canon leads, non-canonical texts make the same change L years later. We compare
# the RATE OF CHANGE (slope) of the two fitted curves, so lasting level gaps do not matter:
# the canon slope is shifted by L years and correlated with the non-canon slope; the L with
# the highest correlation is the lag.  L > 0: canon leads, L < 0: canon follows, L = 0: together.
# Uncertainty: the same is done for N_DRAWS curve pairs drawn from the model's posterior
# (coefficients ~ MVN(beta, Vp)), giving a 95% interval for L.
#
# Screen: a lag can only exist if the canon trajectory differs from the non-canon one
# (difference smooth significant) and non-canon changes at all (year smooth significant).

suppressMessages({ library(mgcv); library(dplyr) })
set.seed(421)

YEARS   <- 1780:1930     # well-covered period (curves are unreliable at the edges)
MAX_LAG <- 40            # lags tried: -40 ... +40 years
N_DRAWS <- 1000
ALPHA   <- 0.05

# same filtering and year scaling as gamm_analyses.ipynb (year_approx is centred and / 100)
df <- read.csv("data/sunset_metadata_1119.csv", na.strings = c("", "NA"))
df <- df[!is.na(df$std_mdd) & df$word_count_sunset >= 500 & df$text_length >= 500 &
         df$filename != "kretzer_timpe_1888.txt", ]
yr_mean <- mean(df$year_approx, na.rm = TRUE)
x <- (YEARS - yr_mean) / 100

gamm_res <- read.csv("output/gamm_results_all.csv")

# best lag for one pair of slope vectors (one value per year)
best_lag <- function(slope_canon, slope_non) {
  n <- length(slope_canon)
  lags <- -MAX_LAG:MAX_LAG
  r <- sapply(lags, function(L) {
    if (L >= 0) cor(slope_canon[1:(n - L)], slope_non[(1 + L):n])     # non-canon later
    else        cor(slope_canon[(1 - L):n], slope_non[1:(n + L)])     # canon later
  })
  c(lag = lags[which.max(r)], r = max(r))
}

lag_for_model <- function(path) {
  m <- readRDS(path)
  grp <- factor(c("FALSE", "TRUE"), levels = levels(m$model$group_ord), ordered = TRUE)
  contrasts(grp) <- "contr.treatment"
  nd <- expand.grid(year_approx = x, group_ord = grp)
  nd$group_ord <- factor(as.character(nd$group_ord), levels = levels(grp), ordered = TRUE)
  contrasts(nd$group_ord) <- "contr.treatment"
  nd$author_id <- m$model$author_id[1]                  # ignored: random effect excluded

  X <- predict(m, newdata = nd, type = "lpmatrix", exclude = "s(author_id)")
  non <- nd$group_ord == "FALSE"

  slopes <- function(beta) {                            # slope per year on the link scale
    eta <- X %*% beta
    list(canon = diff(eta[!non]), non = diff(eta[non]))
  }

  est <- slopes(coef(m))
  point <- best_lag(est$canon, est$non)

  draws <- rmvn(N_DRAWS, coef(m), vcov(m, unconditional = TRUE))
  L <- apply(draws, 1, function(b) { s <- slopes(b); best_lag(s$canon, s$non)["lag"] })

  tibble(lag = point[["lag"]], r = point[["r"]],
         lag_lo = quantile(L, 0.025), lag_hi = quantile(L, 0.975),
         share_canon_leads = mean(L > 0))
}

files <- list.files("output/gamm_models", pattern = "\\.rds$", full.names = TRUE)
out <- bind_rows(lapply(files, function(f) {
  v <- sub("^gamm_(.*)_canon_binary\\.rds$", "\\1", basename(f))
  message(v)
  bind_cols(tibble(variable = v), lag_for_model(f))
}))

out <- out %>%
  left_join(gamm_res %>% select(variable, p_year_adj, p_diff_adj), by = "variable") %>%
  mutate(screened = p_diff_adj < ALPHA & p_year_adj < ALPHA,
         verdict = case_when(
           !screened                  ~ "no detectable lead (parallel or no change)",
           lag_lo > 0                 ~ "canon leads",
           lag_hi < 0                 ~ "canon follows",
           TRUE                       ~ "no clear order")) %>%
  arrange(desc(screened), desc(lag))

print(as.data.frame(out), digits = 3)
write.csv(out, "output/gamm_lags.csv", row.names = FALSE)
