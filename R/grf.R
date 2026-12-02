library(grf); set.seed(42)
tr <- read.csv("data/processed/grf_train.csv"); te <- read.csv("data/processed/grf_test.csv")
xs <- setdiff(names(tr), c("row_id","treatment","visit","conversion")); out <- data.frame(row_id=te$row_id); cal <- NULL
for (y in c("visit","conversion")) {
  cf <- causal_forest(as.matrix(tr[,xs]), tr[[y]], tr$treatment, W.hat=mean(tr$treatment), num.trees=2000, seed=42)
  ct <- test_calibration(cf); print(y); print(ct); print(average_treatment_effect(cf))
  cal <- rbind(cal, data.frame(outcome=y, term=rownames(ct), est=ct[,1], se=ct[,2], p=ct[,4]))
  out[[y]] <- predict(cf, as.matrix(te[,xs]))$predictions }
write.csv(cal, "results/tables/grf_calibration.csv", row.names=FALSE); write.csv(out, "data/processed/grf_scores_test.csv", row.names=FALSE)
