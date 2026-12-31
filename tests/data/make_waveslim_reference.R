# Regenerates tests/data/waveslim_reference.npz (R package waveslim 1.8.4).
# Inputs x100.csv, x127.csv, y127.csv: the x100/x127/y127 arrays from the npz,
# one value per line. Run: Rscript make_waveslim_reference.R
# Note: waveslim's Gaussian CI returns NA when boundary coefficients are masked
# (its ACF helper sees the NAs), so NAs are stripped before wave.variance.

library(waveslim)
J <- 4
for (wf in c("haar","d4","d6","d8","d16","la8","la16","la20")) {
  cat(wf, paste(signif(wave.filter(wf)$lpf, 17), collapse=","), "\n", file="filters.txt", append=TRUE)
  for (n in c(100,127)) {
    x <- scan(sprintf("x%d.csv", n), quiet=TRUE)
    w <- modwt(x, wf, J, boundary="periodic")
    write.table(do.call(cbind, w), sprintf("modwt_%s_%d.csv", wf, n), sep=",", row.names=FALSE, col.names=FALSE)
    m <- mra(x, wf, J, method="modwt", boundary="periodic")
    write.table(do.call(cbind, m), sprintf("mra_%s_%d.csv", wf, n), sep=",", row.names=FALSE, col.names=FALSE)
    wr <- modwt(x, wf, J, boundary="reflection")
    write.table(do.call(cbind, wr), sprintf("modwtrefl_%s_%d.csv", wf, n), sep=",", row.names=FALSE, col.names=FALSE)
    bw <- brick.wall(w, wf)
    for (ty in c("eta3","gaussian")) {
      v <- wave.variance(lapply(bw, function(v) v[!is.na(v)]), type=ty)
      write.table(as.matrix(v), sprintf("wvar_%s_%s_%d.csv", ty, wf, n), sep=",", row.names=FALSE, col.names=FALSE)
    }
  }
  x <- scan("x127.csv", quiet=TRUE); y <- scan("y127.csv", quiet=TRUE)
  bx <- brick.wall(modwt(x, wf, J), wf); by <- brick.wall(modwt(y, wf, J), wf)
  wc <- wave.correlation(bx, by, N=127)
  write.table(wc, sprintf("wcor_%s_127.csv", wf), sep=",", row.names=FALSE, col.names=FALSE)
}
library(waveslim)
J <- 4
x <- scan("x127.csv", quiet=TRUE); y <- scan("y127.csv", quiet=TRUE)
for (wf in c("haar","d4","d6","d8","la8")) {
  bx <- brick.wall(modwt(x, wf, J), wf); by <- brick.wall(modwt(y, wf, J), wf)
  out <- t(sapply(1:J, function(j) spin.correlation(bx[[j]], by[[j]], lag.max=10)))
  write.table(out, sprintf("xcor_%s_127.csv", wf), sep=",", row.names=FALSE, col.names=FALSE)
}
# Alignment (phase.shift) and Fejer-Korovkin references.
library(waveslim)
J <- 4
x <- scan("x127.csv", quiet=TRUE)
for (wf in c("d4","d8","la8","la16","fk8")) {
  z <- phase.shift(modwt(x, wf, J), wf)
  write.table(do.call(cbind, z), sprintf("align_%s_127.csv", wf), sep=",", row.names=FALSE, col.names=FALSE)
}
for (wf in c("fk4","fk6","fk8","fk14","fk22")) {
  w <- modwt(x, wf, J)
  write.table(do.call(cbind, w), sprintf("modwt_%s_127.csv", wf), sep=",", row.names=FALSE, col.names=FALSE)
}
