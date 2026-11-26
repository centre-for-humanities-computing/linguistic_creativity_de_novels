# Canon vs. non-canon in novelty, transience and resonance (run novelty.py first).
# Same GAMM set-up as gamm_analyses.ipynb: canon level effect, year smooth for non-canon, difference
# smooth for the canon, author random intercept. Gaussian family (the scores are roughly normal).

suppressMessages({ library(mgcv); library(itsadug); library(dplyr) })
itsadug::infoMessages("off")
dir.create("figs/novelty", recursive = TRUE, showWarnings = FALSE)

d <- read.csv("output/novelty_scores.csv")
yr_mean <- mean(d$year_approx)
d$year <- (d$year_approx - yr_mean) / 100
d$author_id <- factor(d$gnd)
d$group_ord <- factor(ifelse(d$canon_binary == 1, "TRUE", "FALSE"), levels = c("FALSE", "TRUE"), ordered = TRUE)
contrasts(d$group_ord) <- "contr.treatment"

LABELS <- c(novelty = "Novelty (distance to the previous 20 years)",
            transience = "Transience (distance to the next 20 years)",
            resonance = "Resonance (novelty - transience)")

rows <- list()
for (v in names(LABELS)) {
  f <- as.formula(paste(v, "~ group_ord + s(year, k = 20) + s(year, by = group_ord, k = 20) + s(author_id, bs = 're')"))
  m <- bam(f, data = d, method = "fREML", discrete = TRUE)
  saveRDS(m, file.path("output", paste0("novelty_gamm_", v, ".rds")))
  sm <- summary(m)
  pt <- sm$p.table; st <- sm$s.table
  rows[[v]] <- tibble(variable = v, n = nrow(m$model),
                      b = pt["group_ordTRUE", "Estimate"], se = pt["group_ordTRUE", "Std. Error"],
                      p_group = pt["group_ordTRUE", 4],
                      edf_year = st["s(year)", "edf"], p_year = st["s(year)", "p-value"],
                      edf_diff = st["s(year):group_ordTRUE", "edf"], p_diff = st["s(year):group_ordTRUE", "p-value"])

  png(file.path("figs/novelty", paste0("novelty_gamm_", v, ".png")), width = 1600, height = 1200, res = 250)
  plot_smooth(m, view = "year", plot_all = "group_ord", rm.ranef = TRUE, col = c("black", "red"),
              main = "", xlab = "Approximated year", ylab = LABELS[[v]], xaxt = "n",
              legend_plot_all = FALSE, cex.lab = 0.8,
              xlim = range(m$model$year))        # only where scores exist (no edges)
  yrs <- seq(1750, 1950, by = 50)
  axis(1, at = (yrs - yr_mean) / 100, labels = yrs)
  if (v == "resonance") abline(h = 0, lty = 3)
  legend("topright", legend = c("NON-CANON", "CANON"), col = c("black", "red"), lty = 1, lwd = 2, bty = "n")
  dev.off()
}
res <- bind_rows(rows)
print(as.data.frame(res), digits = 3)
write.csv(res, "output/novelty_gamm_results.csv", row.names = FALSE)
