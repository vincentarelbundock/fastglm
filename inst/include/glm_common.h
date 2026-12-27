#ifndef FASTGLM_GLM_COMMON_H
#define FASTGLM_GLM_COMMON_H

#include "glm_base.h"
#include "families.h"

// Ordinary IRLS updates are independent of the design representation.
// A backend supplies the predictor, weighted solve and covariance. Fused
// backends can replace individual updates when a single pass did the work.
class GlmCommon : public GlmBase<Eigen::VectorXd, Eigen::MatrixXd>
{
protected:
    const Eigen::Map<Eigen::VectorXd> Y;
    const Eigen::Map<Eigen::VectorXd> weights;
    const Eigen::Map<Eigen::VectorXd> offset;

    Rcpp::Function variance_fun;
    Rcpp::Function mu_eta_fun;
    Rcpp::Function linkinv;
    Rcpp::Function dev_resids_fun;
    Rcpp::Function valideta;
    Rcpp::Function validmu;

    int type;
    int rank;
    int fam_code;
    fglm::FamilyParams fam_params;
    bool constant_weights;
    bool factor_ready = false;
    bool halving_exhausted_ = false;

    GlmCommon(int p, const Eigen::Map<Eigen::VectorXd>& y, const Eigen::Map<Eigen::VectorXd>& prior,
              const Eigen::Map<Eigen::VectorXd>& off, Rcpp::Function& variance,
              Rcpp::Function& derivative, Rcpp::Function& inverse, Rcpp::Function& deviance,
              Rcpp::Function& valid_eta, Rcpp::Function& valid_mu, double tolerance, int iterations,
              int method, int family, const fglm::FamilyParams& params)
        : GlmBase<Eigen::VectorXd, Eigen::MatrixXd>(y.size(), p, tolerance, iterations), Y(y),
          weights(prior), offset(off), variance_fun(variance), mu_eta_fun(derivative), linkinv(inverse),
          dev_resids_fun(deviance), valideta(valid_eta), validmu(valid_mu), type(method), rank(p),
          fam_code(family), fam_params(params),
          constant_weights(family == fglm::FAM_GAUSSIAN_IDENTITY || family == fglm::FAM_POISSON_SQRT ||
                           family == fglm::FAM_GAMMA_LOG)
    {
    }

    void update_eta() override = 0;
    void solve_wls(int iter) override = 0;
    void save_vcov() override = 0;

    void update_mu_eta() override
    {
        if (fam_code >= 0) {
            Eigen::Map<const Eigen::ArrayXd> e(eta.data(), eta.size());
            Eigen::Map<Eigen::ArrayXd> d(mu_eta.data(), mu_eta.size());
            fglm::mu_eta(fam_code, fam_params, e, d);
            return;
        }
        Rcpp::NumericVector v = mu_eta_fun(eta);
        std::copy(v.begin(), v.end(), mu_eta.data());
    }

    void update_var_mu() override
    {
        if (fam_code >= 0) {
            Eigen::Map<const Eigen::ArrayXd> m(mu.data(), mu.size());
            Eigen::Map<Eigen::ArrayXd> v(var_mu.data(), var_mu.size());
            fglm::variance(fam_code, fam_params, m, v);
            return;
        }
        Rcpp::NumericVector v = variance_fun(mu);
        std::copy(v.begin(), v.end(), var_mu.data());
    }

    void update_mu() override
    {
        if (fam_code >= 0) {
            Eigen::Map<const Eigen::ArrayXd> e(eta.data(), eta.size());
            Eigen::Map<Eigen::ArrayXd> m(mu.data(), mu.size());
            fglm::linkinv(fam_code, fam_params, e, m);
            return;
        }
        Rcpp::NumericVector v = linkinv(eta);
        std::copy(v.begin(), v.end(), mu.data());
    }

    void update_z() override
    {
        // z <- (eta - offset)[good] + (y - mu)[good]/mu.eta.val[good]
        fglm_par::parallel_blocks(
            nobs, fglm::default_chunk_rows(), [&](Eigen::Index r, Eigen::Index k) {
                z.segment(r, k) =
                    (eta.segment(r, k) - offset.segment(r, k)).array() +
                    (Y.segment(r, k) - mu.segment(r, k)).array() / mu_eta.segment(r, k).array();
            });
    }

    void update_w() override
    {
        // w <- sqrt((weights[good] * mu.eta.val[good]^2)/variance(mu)[good]),
        // or the stable form of stable_weights() for the families that have
        // one (the same choice for every block)
        fglm_par::parallel_blocks(
            nobs, fglm::default_chunk_rows(), [&](Eigen::Index r, Eigen::Index k) {
                if (fam_code >= 0) {
                    Eigen::Map<const Eigen::ArrayXd> m(mu.data() + r, k);
                    Eigen::Map<const Eigen::ArrayXd> me(mu_eta.data() + r, k);
                    Eigen::Map<const Eigen::ArrayXd> pw(weights.data() + r, k);
                    Eigen::Map<Eigen::ArrayXd> ww(w.data() + r, k);
                    if (fglm::stable_weights(fam_code, fam_params, m, me, pw, ww)) return;
                }
                w.segment(r, k) = (weights.segment(r, k).array() *
                                   mu_eta.segment(r, k).array().square() / var_mu.segment(r, k).array())
                                      .sqrt();
            });
    }

    void update_dev_resids() override
    {
        devold = dev;
        update_dev_resids_dont_update_old();
    }

    void update_dev_resids_dont_update_old() override
    {
        if (fam_code >= 0) {
            Eigen::Map<const Eigen::ArrayXd> y(Y.data(), Y.size());
            Eigen::Map<const Eigen::ArrayXd> m(mu.data(), mu.size());
            Eigen::Map<const Eigen::ArrayXd> wt(weights.data(), weights.size());
            dev = fglm::dev_resids_sum(fam_code, fam_params, y, m, wt);
        } else {
            Rcpp::NumericVector dr = dev_resids_fun(Y, mu, weights);
            dev = Rcpp::sum(dr);
        }
    }

    void step_halve() override
    {
        ++halvings_;
        beta = 0.5 * (beta.array() + beta_prev.array());
        update_eta();
        update_mu();
    }

    bool valideta_check()
    {
        if (fam_code >= 0) {
            Eigen::Map<const Eigen::ArrayXd> e(eta.data(), eta.size());
            return fglm::valideta(fam_code, fam_params, e);
        }
        return Rcpp::as<bool>(valideta(eta));
    }

    bool validmu_check()
    {
        if (fam_code >= 0) {
            Eigen::Map<const Eigen::ArrayXd> m(mu.data(), mu.size());
            return fglm::validmu(fam_code, fam_params, m);
        }
        return Rcpp::as<bool>(validmu(mu));
    }

    bool supports_decrement() const override { return true; }
    bool halving_was_exhausted() const override { return halving_exhausted_; }
    bool fit_is_valid() override { return valideta_check() && validmu_check(); }

    void run_step_halving(int& iter) override { halve_steps(iter, true); }

    void halve_steps(int iter, bool check_increase)
    {
        halving_exhausted_ = false;
        int recovery_steps = 0;
        while (!std::isfinite(dev)) {
            if (++recovery_steps > maxit) {
                halving_exhausted_ = true;
                break;
            }
            step_halve();
            update_dev_resids_dont_update_old();
        }
        if (!(valideta_check() && validmu_check())) {
            int halves = 0;
            while (!(valideta_check() && validmu_check())) {
                if (++halves > maxit) {
                    halving_exhausted_ = true;
                    break;
                }
                step_halve();
            }
            update_dev_resids_dont_update_old();
        }
        if (check_increase && (dev - devold) / (0.1 + std::abs(dev)) >= tol && iter > 0) {
            int halves = 0;
            // Rule 0 requires a decrease larger than tol. The decrement
            // rules only require a non-increasing deviance here.
            const double rounding =
                64 * std::numeric_limits<double>::epsilon() * (1 + std::abs(devold));
            while (conv_rule == 0 ? (dev - devold) / (0.1 + std::abs(dev)) >= -tol
                                  : !(dev <= devold + rounding)) {
                if (++halves > maxit) {
                    halving_exhausted_ = true;
                    break;
                }
                step_halve();
                update_dev_resids_dont_update_old();
            }
        }
    }

public:
    int get_rank() override { return rank; }
    Eigen::VectorXd get_weights() override { return weights; }
};

#endif
