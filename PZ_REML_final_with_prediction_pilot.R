#!/usr/bin/env Rscript
# MANUSCRIPT PZ-REML + prediction comparison; optional reference/mtry sensitivity pilot
# Frozen estimator: Q_PZ = Q_REML + 2*(-log(.30)/log(3))*||z||.
# NO isotropy screening. Training data only. Nested, spatially balanced subsets.
# The reported estimate is exp(||z_hat||), NOT a bias-corrected estimate.
#
# Final mode (default): 1000 replications/scenario, n=1000, REML m=400,600.
# Pilot mode: --study pilot, defaults to 10 replications/scenario; compares
# --pilot-anchors 25,50,100 and --pilot-mtry-modes fixed2,sqrt (or oob).
# Both modes use IDENTICAL PZ-REML estimator; pilot sensitivity only changes forests.
# Fixed: rho in [0.02,2], eta in [1e-4,10], ||z|| <= log(10), maxit=120.
# Six starts: isotropic REML, directional residual semivariogram, axial 0/45/90/135 deg.
# Selection: minimum objective among FEASIBLE CONVERGED starts, NO fallback.
# With no feasible converged start, estimation fails and no PZ forecast is made.
# RF settings: 25 shared reference training points, 200 trees, mtry=2 by default;
# --mtry-mode and --anchors options alter prediction study, NOT PZ-REML.
# RF, RF-XY, RFsp, PZ-D-RFsp and oracle-D-RFsp on the identical holdout.
# Rscript PZ_REML_exact_manuscript_joint_simulation_1000.R
# Pilot: Rscript PZ_REML_exact_manuscript_joint_simulation_1000.R --replications 2 --output-dir pz_pilot_2
# Resume: Rscript PZ_REML_exact_manuscript_joint_simulation_1000.R --resume
# IMPORTANT: Never resume using a different configuration.

options(stringsAsFactors = FALSE)
args <- commandArgs(trailingOnly=TRUE)
getarg <- function(name, default) {
  i <- match(paste0('--',name),args)
  if (is.na(i)) return(default)
  if (i==length(args)) stop('Missing argument value for --',name)
  args[i+1L]
}
numvec <- function(name,default) {
  out <- as.numeric(strsplit(getarg(name,default),',',fixed=TRUE)[[1]])
  if (!length(out) || any(!is.finite(out))) stop('Invalid --',name)
  out
}
study <- getarg('study','final') # final or pilot
if (!study %in% c('final','pilot')) stop('Invalid --study; use final or pilot')
B <- as.integer(getarg('replications',if(study=='pilot') '10' else '1000'))
n <- as.integer(getarg('n','1000'))
requested_m <- sort(unique(as.integer(numvec('m-values','400,600'))))
true_rs <- numvec('r-values','1,1.25,1.5,2,3,5')
noises <- numvec('noise-values','0.25,0.5,1')
phi0 <- as.numeric(getarg('phi','30'))
seed0 <- as.integer(getarg('seed','20260909'))
maxit <- as.integer(getarg('maxit','120'))
outdir <- getarg('output-dir',if(study=='pilot') 'pz_prediction_sensitivity_pilot' else 'pz_exact_manuscript_1000')
trees <- as.integer(getarg('trees','200'))
anchors_n <- as.integer(getarg('anchors','25'))
mtry_mode <- getarg('mtry-mode','fixed2') # final default retained for comparability
pilot_anchors <- sort(unique(as.integer(numvec('pilot-anchors','25,50,100'))))
pilot_mtry <- strsplit(getarg('pilot-mtry-modes','fixed2,sqrt'),',',fixed=TRUE)[[1]]
if(any(!pilot_mtry %in% c('fixed2','sqrt','oob')) || any(pilot_anchors<2))
  stop('Invalid pilot settings')
include_oracle <- !('--no-oracle' %in% args)
if (!requireNamespace('ranger',quietly=TRUE)) stop('Install ranger first: install.packages("ranger")')
if (trees<1 || anchors_n<2 || !mtry_mode %in% c('fixed2','sqrt','oob'))
  stop('Invalid --trees, --anchors or --mtry-mode')
resume <- '--resume' %in% args
if (B<1 || n<80 || length(requested_m)<1 || any(requested_m<30) ||
    any(true_rs<1) || any(true_rs>10) || any(noises<=0) ||
    !is.finite(phi0) || maxit<1) stop('Invalid simulation settings')
dir.create(outdir,showWarnings=FALSE,recursive=TRUE)
coef <- 2*(-log(.30)/log(3)) # 2.19180654: FULL coefficient of ||z||
kmax <- log(10)
lower <- c(log(.02),log(1e-4),-kmax,-kmax)
upper <- c(log(2),log(10),kmax,kmax)

z_of <- function(r,phi_deg) {
  a <- phi_deg*pi/180
  log(r)*c(cos(2*a),sin(2*a))
}
phi_of_z <- function(z) {
  if (sqrt(sum(z*z)) < 1e-10) NA_real_ else
    ((atan2(z[2],z[1])*90/pi) %% 180)
}
axial_err <- function(x,y) {
  if (!is.finite(x)) return(NA_real_)
  d <- abs((x %% 180) - (y %% 180))
  min(d,180-d)
}
# Direct smooth expression for H(z) avoids angle singularity at z=0.
H_of_z <- function(z) {
  k <- sqrt(sum(z^2))
  b <- if (k<1e-5) 1+k^2/6+k^4/120 else sinh(k)/k
  matrix(c(cosh(k)-b*z[1],-b*z[2],-b*z[2],cosh(k)+b*z[1]),2,2)
}
# DGP uses exact Euclidean-rotation geometry, independent of H_of_z implementation.
make_data <- function(n,r,phi_deg,noise_sd) {
  loc <- matrix(runif(n*2),n,2)
  x <- cbind(rnorm(n),rnorm(n))
  dx <- outer(loc[,1],loc[,1],'-')
  dy <- outer(loc[,2],loc[,2],'-')
  a <- phi_deg*pi/180
  u <- cos(a)*dx + sin(a)*dy
  v <- -sin(a)*dx + cos(a)*dy
  d <- sqrt(pmax(u^2/r+r*v^2,0))
  K <- exp(-d/.25)
  diag(K) <- diag(K)+1e-9
  w <- as.numeric(t(chol(K)) %*% rnorm(n))
  y <- x[,1]+.5*x[,2]+w+rnorm(n,sd=noise_sd)
  list(loc=loc,x=x,y=y)
}
# Use training locations ONLY. Round-robin through 5x5 spatial cells,
# shuffle inside cells once: prefixes produce nested subsets.
ordered_training <- function(loc) {
  train <- which(!(loc[,1]>=.5 & loc[,2]>=.5))
  L <- loc[train,,drop=FALSE]
  cell <- pmin(4L,floor(L[,1]*5))+5L*pmin(4L,floor(L[,2]*5))
  groups <- lapply(split(train,cell),function(ids) ids[sample.int(length(ids))])
  cursor <- rep(1L,length(groups))
  ordered <- integer(0)
  repeat {
    changed <- FALSE
    for (j in seq_along(groups)) {
      if (cursor[j] <= length(groups[[j]])) {
        ordered <- c(ordered,groups[[j]][cursor[j]])
        cursor[j] <- cursor[j]+1L
        changed <- TRUE
      }
    }
    if (!changed) break
  }
  ordered
}
# Precompute spatial pairwise differences once per subset.
prepare <- function(loc,y,X) {
  list(dx=outer(loc[,1],loc[,1],'-'),
       dy=outer(loc[,2],loc[,2],'-'), y=as.numeric(y),X=X,
       df=length(y)-ncol(X))
}
# Profiled REML negative twice-log-likelihood (constants removed).
# theta=(log(rho), log(eta), z1,z2), eta=tau^2/sigma^2.
objective <- function(theta,dat,penalty=coef) {
  if (any(!is.finite(theta))) return(1e12)
  z <- theta[3:4]
  k <- sqrt(sum(z*z))
  if (k>kmax+1e-9) return(1e10+1e8*(k-kmax)^2)
  rho <- exp(theta[1]); eta <- exp(theta[2]); H <- H_of_z(z)
  tryCatch({
    d2 <- H[1,1]*dat$dx^2 + 2*H[1,2]*dat$dx*dat$dy + H[2,2]*dat$dy^2
    V <- exp(-sqrt(pmax(d2,0))/rho)
    diag(V) <- diag(V)+eta+1e-9
    U <- chol(V)
    # Solve V^-1 X and V^-1 y by Cholesky
    ViX <- backsolve(U,forwardsolve(t(U),dat$X))
    Viy <- backsolve(U,forwardsolve(t(U),dat$y))
    XtViX <- crossprod(dat$X,ViX)
    Ux <- chol(XtViX)
    beta <- backsolve(Ux,forwardsolve(t(Ux),crossprod(dat$X,Viy)))
    resid <- as.numeric(dat$y-dat$X%*%beta)
    Vi_resid <- backsolve(U,forwardsolve(t(U),resid))
    q <- sum(resid*Vi_resid)
    if (!is.finite(q) || q<=0 || dat$df<=0) return(1e12)
    val <- dat$df*log(q/dat$df)+2*sum(log(diag(U)))+
      2*sum(log(diag(Ux)))+penalty*k
    if (is.finite(val)) val else 1e12
  },error=function(e) 1e12)
}
# Robust isotropic starting point; rho and eta are optimized with z=0.
iso_start <- function(dat) {
  init <- log(c(.25,.25))
  op <- tryCatch(optim(init,function(v) objective(c(v,0,0),dat,0),
      method='L-BFGS-B',lower=lower[1:2],upper=upper[1:2],
      control=list(maxit=100)),error=function(e) NULL)
  if (!is.null(op) && op$convergence==0 && is.finite(op$value) && op$value<1e9)
    init <- op$par
  c(init,0,0)
}
geometry_start <- function(loc,y,X) {
  e <- as.numeric(y-X%*%qr.solve(X,y))
  ij <- which(upper.tri(matrix(FALSE,nrow(loc),nrow(loc))),arr.ind=TRUE)
  dx <- loc[ij[,2],1]-loc[ij[,1],1]
  dy <- loc[ij[,2],2]-loc[ij[,1],2]
  d <- sqrt(dx^2+dy^2)
  keep <- d>1e-10 & d<=median(d[d>1e-10])
  if(sum(keep)<20) return(c(0,0))
  angle <- (atan2(dy[keep],dx[keep])*180/pi) %% 180
  gamma <- .5*(e[ij[keep,2]]-e[ij[keep,1]])^2
  centers <- seq(0,165,15)
  scores <- vapply(centers,function(c0) {
    dd <- abs(((angle-c0+90)%%180)-90)
    if(sum(dd<=15)<5) NA_real_ else median(gamma[dd<=15])
  },numeric(1))
  if(all(!is.finite(scores))) return(c(0,0))
  best <- which.min(replace(scores,!is.finite(scores),Inf))
  contrast <- max(scores,na.rm=TRUE)/max(min(scores,na.rm=TRUE),1e-12)
  z_of(min(2.5,max(1.1,sqrt(max(1,contrast)))),centers[best])
}
# Central derivative is descriptive only. The radial penalty is nonsmooth at z=0;
# box/radial boundaries also make naive gradient norms unsuitable as pass/fail tests.
fd_max <- function(f,x) {
  ans <- numeric(length(x))
  for(j in seq_along(x)) {
    h <- 1e-5*max(1,abs(x[j]))
    aa <- x; bb <- x
    aa[j] <- min(upper[j],x[j]+h)
    bb[j] <- max(lower[j],x[j]-h)
    if(aa[j]==bb[j]) {ans[j]<-NA_real_;next}
    ans[j]<-(f(aa)-f(bb))/(aa[j]-bb[j])
  }
  if (all(!is.finite(ans))) NA_real_ else max(abs(ans[is.finite(ans)]))
}
fit_pz <- function(dat,loc) {
  iso <- iso_start(dat)
  zg <- geometry_start(loc,dat$y,dat$X)
  starts <- list(iso=iso,geometry=c(iso[1:2],zg))
  for(ph in c(0,45,90,135))
    starts[[paste0('angle_',ph)]] <- c(iso[1:2],z_of(1.35,ph))
  f <- function(par) objective(par,dat,coef)
  audit <- vector('list',length(starts)); sols <- list()
  for(j in seq_along(starts)) {
    start_name <- names(starts)[j]
    op <- tryCatch(optim(starts[[j]],f,method='L-BFGS-B',
      lower=lower,upper=upper,
      control=list(maxit=maxit,factr=1e7)),error=function(e) NULL)
    feasible <- !is.null(op) && is.finite(op$value) && op$value<1e9 &&
      all(is.finite(op$par)) && sqrt(sum(op$par[3:4]^2))<=kmax+1e-7
    converged <- feasible && op$convergence==0
    audit[[j]] <- data.frame(start=start_name,converged=converged,
      feasible=feasible,objective=if(feasible)op$value else NA_real_,
      grad_max=if(feasible)fd_max(f,op$par) else NA_real_,
      r_at_max=if(feasible) sqrt(sum(op$par[3:4]^2))>=kmax-1e-4 else NA,
      message=if(is.null(op))'optim error' else as.character(op$message))
    if(feasible) sols[[length(sols)+1L]] <- list(op=op,converged=converged,start=start_name)
  }
  # EXACTLY as in the manuscript: only feasible AND converged candidates
  # qualify for selection. If none converge, return a failed fit (NA estimates).
  choices <- Filter(function(s) isTRUE(s$converged), sols)
  chosen <- if(length(choices))
    choices[[which.min(vapply(choices,function(x)x$op$value,numeric(1)))]] else NULL
  list(chosen=chosen,audit=do.call(rbind,audit),iso=iso)
}


# --------------------- Predictive models (new code) ---------------------------
# Training/test split and distance orientation use exactly the same definition
# as the original DGP. Only candidate-selection fallback differs from earlier versions:
# a nonconverged feasible solution is NOT accepted under the manuscript rule.
# Reference anchors are sampled from TRAINING locations only, shared across RFsp
# and D-RFsp. RF-XY replaces RF-XYT because the DGP has no temporal variable.
# Ranger fits are seeded explicitly, after BOTH REML subset fits are completed.

# Directional distances: u along principal axis, v perpendicular.
distance_features <- function(loc,anchors,r=1,phi_deg=0) {
  dx <- outer(loc[,1],anchors[,1],'-')
  dy <- outer(loc[,2],anchors[,2],'-')
  a <- phi_deg*pi/180
  u <- cos(a)*dx+sin(a)*dy
  v <- -sin(a)*dx+cos(a)*dy
  d <- sqrt(pmax(u*u/r+r*v*v,0))
  out <- as.data.frame(d)
  names(out) <- paste0('d',seq_len(ncol(out)))
  out
}
forest_features <- function(data,idx,anchors,kind,r=1,phi=0) {
  x <- data.frame(x1=data$x[idx,1],x2=data$x[idx,2])
  if(kind=='RF') return(x)
  if(kind=='RF-XY') return(cbind(x,x_coord=data$loc[idx,1],y_coord=data$loc[idx,2]))
  if(kind=='RFsp') return(cbind(x,distance_features(data$loc[idx,,drop=FALSE],anchors)))
  if(kind %in% c('PZ-D-RFsp','Oracle-D-RFsp'))
    return(cbind(x,distance_features(data$loc[idx,,drop=FALSE],anchors,r,phi)))
  stop('Unknown model: ',kind)
}

# Training-only hyperparameter selection. Default fixed2 preserves the original
# forest specifications. 'sqrt' uses floor(sqrt(p)); 'oob' selects mtry by
# out-of-bag error computed from TRAINING data only (more computational work).
choose_mtry <- function(tr,y,seed,mode=mtry_mode) {
  p <- ncol(tr)
  if(mode=='fixed2') return(min(2L,p))
  if(mode=='sqrt') return(max(1L,as.integer(floor(sqrt(p)))))
  candidates <- sort(unique(pmax(1L,pmin(p,as.integer(c(2,sqrt(p),p/3,p/2,p))))))
  err <- vapply(candidates,function(k) {
    tryCatch({
      set.seed(seed)
      f <- ranger::ranger(x=tr,y=y,num.trees=trees,mtry=k,
        min.node.size=5L,replace=TRUE,sample.fraction=1,
        seed=seed,num.threads=1L,write.forest=FALSE)
      if(is.finite(f$prediction.error)) f$prediction.error else Inf
    },error=function(e) Inf)
  },numeric(1))
  if(all(!is.finite(err))) stop('All OOB mtry candidates failed')
  candidates[which.min(err)]
}
fit_predict <- function(model,data,train,test,anchors,r,phi,seed,mode=mtry_mode) {
  tr <- forest_features(data,train,anchors,model,r,phi)
  te <- forest_features(data,test, anchors,model,r,phi)
  stopifnot(identical(names(tr),names(te)))
  mt <- choose_mtry(tr,data$y[train],seed,mode=mode)
  set.seed(seed)
  fit <- ranger::ranger(x=tr,y=data$y[train],num.trees=trees,
                        mtry=mt,min.node.size=5L,
                        replace=TRUE,sample.fraction=1,
                        seed=seed,num.threads=1L,write.forest=TRUE)
  as.numeric(predict(fit,data=te,num.threads=1L)$predictions)
}

metrics <- function(actual,pred) {
  e <- pred-actual
  c(rmse=sqrt(mean(e^2)),mae=mean(abs(e)),
    r2=if(sum((actual-mean(actual))^2)>0)
          1-sum(e^2)/sum((actual-mean(actual))^2) else NA_real_)
}

# ----------------------------- Output management -----------------------------
estfile <- file.path(outdir,'replication_estimates.csv')
audfile <- file.path(outdir,'optimizer_starts.csv')
predfile <- file.path(outdir,'prediction_metrics.csv')
sumfile <- file.path(outdir,'summary.csv')
poolsfile <- file.path(outdir,'pooled_summary.csv')
predsumfile <- file.path(outdir,'prediction_summary.csv')
sensfile <- file.path(outdir,'prediction_sensitivity.csv')
senssumfile <- file.path(outdir,'prediction_sensitivity_summary.csv')
configfile <- file.path(outdir,'configuration.txt')
config <- c(sprintf('study=%s; n=%s; B=%s; requested_m=%s; r0=%s; noise_sd=%s; phi0=%s',
  study,n,B,paste(requested_m,collapse=','),paste(true_rs,collapse=','),
  paste(noises,collapse=','),phi0),
  sprintf('coefficient c = %.12f (Q_R + c*||z||); no screening',coef),
  'Training = all except upper-right quadrant; nested spatially balanced subsets.',
  'Simulation fixed domain [0,1]^2; covariance exp(-d/.25); spatial variance=1.',
  'Optimization: six starts, L-BFGS-B, circular r<=10 via objective barrier.',
  sprintf('Prediction: ranger RF RF-XY RFsp PZ-D-RFsp; oracle=%s; trees=%d; anchors=%d',
          include_oracle,trees,anchors_n),
  sprintf('RF mtry_mode=%s; min.node.size=5; anchors from first training locations.',mtry_mode),
  sprintf('Pilot anchors=%s; pilot mtry modes=%s; pilot uses largest requested m only.',
          paste(pilot_anchors,collapse=','),paste(pilot_mtry,collapse=',')),
  'Exact manuscript v3: only converged feasible candidates; last record wins; failed fits/predictions retried.',
  sprintf('Seed=%s; R version=%s',seed0,R.version.string))
if (!resume) {
  if (any(file.exists(c(estfile,audfile,predfile,sensfile))))
    stop('Existing outputs found. Use --resume or select a new --output-dir.')
  writeLines(config,configfile)
} else {
  if(!file.exists(configfile)) stop('Cannot resume: configuration.txt missing')
  if (!identical(readLines(configfile,warn=FALSE),config))
    stop('Resume configuration mismatch. Use original options or new output directory.')
}
append_rows <- function(df,path) {
  if(!nrow(df)) return(invisible(NULL))
  write.table(df,path,append=file.exists(path),row.names=FALSE,
              col.names=!file.exists(path),sep=',',quote=TRUE,na='')
}
read_existing <- function(path) if(file.exists(path)) read.csv(path) else data.frame()
# The latest record for each key wins, preventing an old failed row from
# masking its successful retry. Output files retain an append-only audit trail.
latest_records <- function(df,fields) {
  if(!nrow(df)) return(df)
  keyvec <- do.call(paste,c(df[fields],sep='|'))
  df[!duplicated(keyvec,fromLast=TRUE),,drop=FALSE]
}
valid_est <- function(row) {
  !is.null(row) && nrow(row)==1L && isTRUE(row$success[1]) &&
    all(is.finite(c(row$r_hat,row$rho_hat,row$eta_hat,row$kappa_hat,
                    row$z1_hat,row$z2_hat))) &&
    (is.finite(row$phi_hat) || row$kappa_hat<1e-10)
}
valid_pred <- function(row) {
  !is.null(row) && nrow(row)==1L &&
    all(is.finite(c(row$rmse,row$mae,row$r2)))
}
old_est <- latest_records(read_existing(estfile),c('r0','noise_sd','rep','m_requested'))
old_pred <- latest_records(read_existing(predfile),c('r0','noise_sd','rep','m_requested','model'))
key <- function(r0,noise,rep,m) paste(r0,noise,rep,m,sep='|')
key_est <- if(nrow(old_est)) with(old_est,key(r0,noise_sd,rep,m_requested)) else character(0)
key_pred <- if(nrow(old_pred)) with(old_pred,paste(key(r0,noise_sd,rep,m_requested),model,sep='|')) else character(0)
lookup_est <- function(id) {
  i <- match(id,key_est)
  if(is.na(i)) NULL else old_est[i,,drop=FALSE]
}
lookup_pred <- function(id) {
  i <- match(id,key_pred)
  if(is.na(i)) NULL else old_pred[i,,drop=FALSE]
}
# Update in-memory cache after every append, including on a resumed run.
cache_est <- function(row) {
  id <- key(row$r0,row$noise_sd,row$rep,row$m_requested)
  i <- match(id,key_est)
  if(is.na(i)) {
    old_est <<- rbind(old_est,row)
    key_est <<- c(key_est,id)
  } else old_est[i,] <<- row
}
cache_pred <- function(row) {
  id <- paste(key(row$r0,row$noise_sd,row$rep,row$m_requested),row$model,sep='|')
  i <- match(id,key_pred)
  if(is.na(i)) {
    old_pred <<- rbind(old_pred,row)
    key_pred <<- c(key_pred,id)
  } else old_pred[i,] <<- row
}
store_est <- function(row) {append_rows(row,estfile);cache_est(row)}
store_pred <- function(row) {append_rows(row,predfile);cache_pred(row)}
all_models <- c('RF','RF-XY','RFsp','PZ-D-RFsp',if(include_oracle) 'Oracle-D-RFsp')
old_sens <- if(study=='pilot') latest_records(read_existing(sensfile),
  c('r0','noise_sd','rep','m_requested','anchors','mtry_mode','model')) else data.frame()
sensitivity_completed <- if(nrow(old_sens)) {
  good_sens <- is.finite(old_sens$rmse) & is.finite(old_sens$mae)
  with(old_sens[good_sens,,drop=FALSE],
       paste(r0,noise_sd,rep,m_requested,anchors,mtry_mode,model,sep='|'))
} else character(0)

cat(sprintf('Joint validation: B=%d, n=%d, REML m=%s, forests=%d trees\n',
            B,n,paste(requested_m,collapse=','),trees))
for(r0 in true_rs) for(noise in noises) {
  cat(sprintf('Scenario: r0=%g, noise SD=%g\n',r0,noise));flush.console()
  for(rep in seq_len(B)) {
    # Identical dataset seed and generation as the ORIGINAL estimation script.
    dataseed <- as.integer((seed0+round(r0*10000)+round(noise*100000)+rep*12347)%%2147483646)
    set.seed(dataseed)
    data <- make_data(n,r0,phi0,noise)
    order <- ordered_training(data$loc)
    train <- order
    test <- which(data$loc[,1]>=.5 & data$loc[,2]>=.5)
    if(length(test)<1 || length(train)<max(requested_m))
      stop('Not enough train/test observations for requested subset sizes')
    anchors <- data$loc[head(train,min(anchors_n,length(train))),,drop=FALSE]
    fitted <- list()
    # Fit BOTH estimation subsets first, in exactly the original loop order.
    for(m_requested in requested_m) {
      id <- key(r0,noise,rep,m_requested)
      cached <- lookup_est(id)
      if(valid_est(cached)) {
        fitted[[as.character(m_requested)]] <- cached
        next
      }
      idx <- head(order,m_requested)
      m_actual <- length(idx)
      L <- data$loc[idx,,drop=FALSE]
      X <- cbind(intercept=1,data$x[idx,,drop=FALSE])
      dat <- prepare(L,data$y[idx],X)
      res <- fit_pz(dat,L)               # Manuscript-consistent strict convergence selection
      truth <- c(log(.25),log(noise^2),z_of(r0,phi0))
      obj_truth <- objective(truth,dat,coef)
      aud <- res$audit
      aud$r0 <- r0; aud$noise_sd <- noise; aud$rep <- rep
      aud$m_requested <- m_requested; aud$m_actual <- m_actual
      append_rows(aud,audfile)
      chosen <- res$chosen
      if(is.null(chosen)) {
        row <- data.frame(r0=r0,noise_sd=noise,phi0=phi0,rep=rep,
          m_requested=m_requested,m_actual=m_actual,seed=dataseed,
          success=FALSE,chosen_start=NA_character_,r_hat=NA_real_,
          phi_hat=NA_real_,phi_abs_error=NA_real_,kappa_hat=NA_real_,
          z1_hat=NA_real_,z2_hat=NA_real_,rho_hat=NA_real_,eta_hat=NA_real_,
          objective=NA_real_,objective_true=obj_truth,
          objective_excess=NA_real_,bound_hit=NA,selected_gradient=NA_real_)
      } else {
        op <- chosen$op; z <- op$par[3:4]; k <- sqrt(sum(z*z)); ph <- phi_of_z(z)
        row <- data.frame(r0=r0,noise_sd=noise,phi0=phi0,rep=rep,
          m_requested=m_requested,m_actual=m_actual,seed=dataseed,
          success=chosen$converged,chosen_start=chosen$start,
          r_hat=exp(k),phi_hat=ph,
          phi_abs_error=if(r0==1) NA_real_ else axial_err(ph,phi0),
          kappa_hat=k,z1_hat=z[1],z2_hat=z[2],
          rho_hat=exp(op$par[1]),eta_hat=exp(op$par[2]),
          objective=op$value,objective_true=obj_truth,
          objective_excess=op$value-obj_truth,
          bound_hit=k>=kmax-1e-4,
          selected_gradient=aud$grad_max[match(chosen$start,aud$start)])
      }
      store_est(row)
      fitted[[as.character(m_requested)]] <- row
    }

    # Fit common baselines once per generated dataset, then replicate their
    # identical predictions for each m for strictly paired table comparisons.
    preds <- list()
    forest_seed <- as.integer((dataseed+13579L)%%2147483646L)
    for(model in c('RF','RF-XY','RFsp',if(include_oracle) 'Oracle-D-RFsp')) {
      pending <- vapply(requested_m,function(mm) {
        pred_id <- paste(key(r0,noise,rep,mm),model,sep='|')
        !valid_pred(lookup_pred(pred_id))
      },logical(1))
      if(!any(pending)) next
      result <- tryCatch({
        pr <- fit_predict(model,data,train,test,anchors,r0,phi0,forest_seed)
        metrics(data$y[test],pr)
      },error=function(e) {warning(sprintf('Forest %s failed: %s',model,conditionMessage(e)));rep(NA_real_,3)})
      names(result) <- c('rmse','mae','r2')
      for(mm in requested_m) {
        pred_id <- paste(key(r0,noise,rep,mm),model,sep='|')
        if(valid_pred(lookup_pred(pred_id))) next
        store_pred(data.frame(r0=r0,noise_sd=noise,phi0=phi0,rep=rep,
          m_requested=mm,model=model,rmse=result['rmse'],mae=result['mae'],
          r2=result['r2'],r_used=if(model=='Oracle-D-RFsp') r0 else NA_real_,
          phi_used=if(model=='Oracle-D-RFsp') phi0 else NA_real_,
          n_train=length(train),n_test=length(test)))
      }
    }
    for(mm in requested_m) {
      pred_id <- paste(key(r0,noise,rep,mm),'PZ-D-RFsp',sep='|')
      if(valid_pred(lookup_pred(pred_id))) next
      row <- fitted[[as.character(mm)]]
      if(!is.null(row) && isTRUE(row$success) &&
         is.finite(row$r_hat) &&
         (is.finite(row$phi_hat) ||
          (is.finite(row$kappa_hat) && row$kappa_hat < 1e-10))) {
        # Under isotropy orientation is unidentified, but phi=0 gives
        # the exact same Euclidean distances as every other angle.
        phi_for_distance <- if(is.finite(row$phi_hat)) row$phi_hat else 0
        result <- tryCatch({
          pr <- fit_predict('PZ-D-RFsp',data,train,test,anchors,
                            row$r_hat,phi_for_distance,forest_seed)
          metrics(data$y[test],pr)
        },error=function(e) {warning(conditionMessage(e));rep(NA_real_,3)})
      } else result <- rep(NA_real_,3)
      names(result) <- c('rmse','mae','r2')
      store_pred(data.frame(r0=r0,noise_sd=noise,phi0=phi0,rep=rep,
        m_requested=mm,model='PZ-D-RFsp',rmse=result['rmse'],
        mae=result['mae'],r2=result['r2'],
        r_used=if(!is.null(row))row$r_hat else NA_real_,
        phi_used=if(!is.null(row))row$phi_hat else NA_real_,
        n_train=length(train),n_test=length(test)))
    }
    # Independent PREDICTION-ONLY sensitivity analysis (pilot mode).
    # No additional PZ-REML fitting is performed. Uses the larger m estimate
    # on exactly the same dataset, holdout, and seed as the primary comparison.
    if (study=='pilot') {
      mm <- max(requested_m)
      estimate <- fitted[[as.character(mm)]]
      for (a_n in pilot_anchors) for (mode in pilot_mtry) {
        aa <- data$loc[head(train,min(a_n,length(train))),,drop=FALSE]
        for (model in all_models) {
          sid <- paste(r0,noise,rep,mm,a_n,mode,model,sep='|')
          if (sid %in% sensitivity_completed) next
          rr <- if(model=='Oracle-D-RFsp') r0 else 1
          pp <- if(model=='Oracle-D-RFsp') phi0 else 0
          fit_valid <- TRUE
          if(model=='PZ-D-RFsp') {
            fit_valid <- valid_est(estimate)
            if(fit_valid) {
              rr <- estimate$r_hat
              pp <- if(is.finite(estimate$phi_hat)) estimate$phi_hat else 0
            }
          }
          mval <- NA_integer_
          out <- rep(NA_real_,3)
          errtxt <- ''
          if(fit_valid) {
            run <- tryCatch({
              tr <- forest_features(data,train,aa,model,rr,pp)
              mt <- choose_mtry(tr,data$y[train],forest_seed,mode=mode)
              te <- forest_features(data,test,aa,model,rr,pp)
              set.seed(forest_seed)
              f <- ranger::ranger(x=tr,y=data$y[train],num.trees=trees,
                     mtry=mt,min.node.size=5L,replace=TRUE,
                     sample.fraction=1,seed=forest_seed,num.threads=1L,
                     write.forest=TRUE)
              met <- metrics(data$y[test],
                as.numeric(predict(f,data=te,num.threads=1L)$predictions))
              list(mtry=mt,met=met,error='')
            },error=function(e) list(mtry=NA_integer_,met=rep(NA_real_,3),
                                    error=conditionMessage(e)))
            mval <- run$mtry;out <- run$met;errtxt <- run$error
          } else errtxt <- 'PZ-REML fit unavailable'
          record <- data.frame(r0=r0,noise_sd=noise,rep=rep,
            m_requested=mm,anchors=a_n,mtry_mode=mode,model=model,
            selected_mtry=mval,rmse=as.numeric(out[1]),
            mae=as.numeric(out[2]),r2=as.numeric(out[3]),
            error=errtxt)
          append_rows(record,sensfile)
          if(is.finite(record$rmse) && is.finite(record$mae))
            sensitivity_completed <- c(sensitivity_completed,sid)
        }
      }
    }
    if(rep%%5==0L || rep==B) {
      cat(sprintf('  Completed %d/%d replications\n',rep,B));flush.console()
    }
  }
}

# ------------------------------- Summaries -----------------------------------
all <- read.csv(estfile)
all <- latest_records(all,c('r0','noise_sd','rep','m_requested'))
num_mean <- function(x) if(!any(is.finite(x))) NA_real_ else mean(x[is.finite(x)])
num_sd <- function(x) if(sum(is.finite(x))<2) NA_real_ else sd(x[is.finite(x)])
num_rmse <- function(x) if(!any(is.finite(x))) NA_real_ else sqrt(mean(x[is.finite(x)]^2))
res <- list()
for(r0 in true_rs) for(noise in noises) for(mm in requested_m) {
  df <- all[abs(all$r0-r0)<1e-8 & abs(all$noise_sd-noise)<1e-8 &
              all$m_requested==mm,,drop=FALSE]
  res[[length(res)+1L]] <- data.frame(r0=r0,noise_sd=noise,m_requested=mm,
    B_complete=nrow(df),m_actual_mean=num_mean(df$m_actual),
    fit_convergence_rate=num_mean(as.numeric(df$success)),
    mean_r=num_mean(df$r_hat),median_r=if(any(is.finite(df$r_hat)))median(df$r_hat,na.rm=TRUE) else NA_real_,
    bias_r=num_mean(df$r_hat-r0),sd_r=num_sd(df$r_hat),rmse_r=num_rmse(df$r_hat-r0),
    phi_mae=if(r0==1) NA_real_ else num_mean(df$phi_abs_error),
    phi_rmse=if(r0==1) NA_real_ else num_rmse(df$phi_abs_error),
    mean_rho=num_mean(df$rho_hat),mean_eta=num_mean(df$eta_hat),
    mean_kappa=num_mean(df$kappa_hat),
    bias_kappa=num_mean(df$kappa_hat-log(r0)),
    rmse_kappa=num_rmse(df$kappa_hat-log(r0)),
    r_max_hit_rate=num_mean(as.numeric(df$bound_hit)),
    objective_excess_positive_rate=num_mean(as.numeric(df$objective_excess>1e-5)))
}
write.csv(do.call(rbind,res),sumfile,row.names=FALSE,na='')
pooled <- list()
for(mm in requested_m) for(nn in c(NA_real_,noises)) {
  dd <- all[all$m_requested==mm,,drop=FALSE]
  if(is.finite(nn)) dd <- dd[abs(dd$noise_sd-nn)<1e-8,,drop=FALSE]
  pooled[[length(pooled)+1L]] <- data.frame(m_requested=mm,noise_sd=nn,
    n_estimates=sum(is.finite(dd$r_hat)),
    pooled_rmse_r=num_rmse(dd$r_hat-dd$r0),
    pooled_rmse_kappa=num_rmse(dd$kappa_hat-log(dd$r0)),
    pooled_mean_absolute_error_r=num_mean(abs(dd$r_hat-dd$r0)),
    selected_convergence_rate=num_mean(as.numeric(dd$success)),
    r_upper_bound_rate=num_mean(as.numeric(dd$bound_hit)))
}
write.csv(do.call(rbind,pooled),poolsfile,row.names=FALSE,na='')

pred <- read.csv(predfile)
pred <- latest_records(pred,c('r0','noise_sd','rep','m_requested','model'))
base <- pred[pred$model=='RFsp',c('r0','noise_sd','rep','m_requested','rmse','mae')]
names(base)[5:6] <- c('rfsp_rmse','rfsp_mae')
pred <- merge(pred,base,by=c('r0','noise_sd','rep','m_requested'),all.x=TRUE,sort=FALSE)
pred$delta_rmse <- pred$rmse-pred$rfsp_rmse # negative means better than RFsp
pred$delta_mae <- pred$mae-pred$rfsp_mae
pred$beats_rfsp <- ifelse(is.finite(pred$delta_rmse),pred$delta_rmse<0,NA)
write.csv(pred,file.path(outdir,'prediction_paired_differences.csv'),row.names=FALSE,na='')
ps <- list()
for(r0 in true_rs) for(noise in noises) for(mm in requested_m) for(model in all_models) {
  df <- pred[abs(pred$r0-r0)<1e-8 & abs(pred$noise_sd-noise)<1e-8 &
             pred$m_requested==mm & pred$model==model,,drop=FALSE]
  ps[[length(ps)+1L]] <- data.frame(r0=r0,noise_sd=noise,m_requested=mm,
    model=model,B_complete=nrow(df),B_valid=sum(is.finite(df$rmse)),
    mean_RMSE=num_mean(df$rmse),sd_RMSE=num_sd(df$rmse),
    mean_MAE=num_mean(df$mae),mean_R2=num_mean(df$r2),
    mean_delta_RMSE_vs_RFsp=num_mean(df$delta_rmse),
    win_rate_vs_RFsp=num_mean(as.numeric(df$beats_rfsp)),
    sd_delta_RMSE=num_sd(df$delta_rmse))
}
write.csv(do.call(rbind,ps),predsumfile,row.names=FALSE,na='')
cat('FINISHED.\nParameter summary: ',sumfile,'\nPrediction summary: ',predsumfile,
    '\nIndividual estimates: ',estfile,'\nPrediction metrics: ',predfile,
    '\nOptimizer starts: ',audfile,'\n')

if(study=='pilot' && file.exists(sensfile)) {
  sens <- latest_records(read.csv(sensfile),
    c('r0','noise_sd','rep','m_requested','anchors','mtry_mode','model'))
  rfsp <- sens[sens$model=='RFsp',c('r0','noise_sd','rep','m_requested','anchors','mtry_mode','rmse')]
  names(rfsp)[7] <- 'rfsp_rmse'
  sens <- merge(sens,rfsp,by=c('r0','noise_sd','rep','m_requested','anchors','mtry_mode'),
                all.x=TRUE,sort=FALSE)
  sens$delta_rmse <- sens$rmse-sens$rfsp_rmse
  write.csv(sens,file.path(outdir,'prediction_sensitivity_paired.csv'),row.names=FALSE,na='')
  keys <- unique(sens[c('anchors','mtry_mode','model')])
  rows <- lapply(seq_len(nrow(keys)),function(i) {
    k <- keys[i,]
    x <- sens[sens$anchors==k$anchors & sens$mtry_mode==k$mtry_mode &
              sens$model==k$model,,drop=FALSE]
    data.frame(anchors=k$anchors,mtry_mode=k$mtry_mode,model=k$model,
      n_attempted=nrow(x),n_valid=sum(is.finite(x$rmse)),
      mean_rmse=num_mean(x$rmse),mean_mae=num_mean(x$mae),
      mean_r2=num_mean(x$r2),mean_delta_rmse_vs_rfsp=num_mean(x$delta_rmse),
      rfsp_win_fraction=num_mean(as.numeric(x$delta_rmse<0)))
  })
  write.csv(do.call(rbind,rows),senssumfile,row.names=FALSE,na='')
  cat('Pilot sensitivity summary: ',senssumfile,'\n')
}
