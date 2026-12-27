#ifndef FASTGLM_GLM_MATRIX_H
#define FASTGLM_GLM_MATRIX_H

#include <utility>
#include "glm_common.h"
#include "bias_reduction.h"
#include "boundary_step.h"

// Dense and sparse matrices also support constrained and bias-reduced
// steps. Keep operations that require access to actual rows here.
template <class Design> class GlmMatrix : public GlmCommon
{
protected:
    const Design X;
    bool firth_;
    double log_det_XtWX_;
    Eigen::MatrixXd A_prev;
    bool A_prev_available;
    fglm::GammaWeightGroups dispersion_weight_groups;
    Eigen::VectorXd constant_leverages;
    Eigen::VectorXd gamma_adjustment;
    double gamma_step_phi = 1;
    bool gamma_step_failed = false;
    bool gamma_initial_consistent = false;
    bool firth_step_failed = false;
    bool firth_step_limited = false;
    bool firth_step_halved_ = false; // a step of the current iteration was halved
    int firth_step_reductions = 0;
    fglm::BinomialFirthWorking binomial_working;
    bool binomial_current = false;
    void refresh_binomial_working()
    {
        if (!binomial_current) {
            // A proposed step may be nonfinite before step control. Defer
            // validation until the accepted state supplies a scoring update.
            binomial_working.update(fam_code, eta, Y, weights, true, false);
            binomial_current = true;
        }
    }

    template <class... Args>
    GlmMatrix(const Design& x, bool firth, Args&&... args)
        : GlmCommon(x.cols(), std::forward<Args>(args)...), X(x), firth_(firth), log_det_XtWX_(0.0),
          A_prev(x.cols(), x.cols()), A_prev_available(false)
    {
    }

    virtual double compute_firth_phi() = 0;
    virtual Eigen::VectorXd information_solve(const Eigen::VectorXd& rhs) = 0;
    virtual double information_quadratic(const Eigen::VectorXd& delta) = 0;

    void update_mu_eta() override
    {
        GlmCommon::update_mu_eta();
        if (firth_ && fglm::bounded_firth_predictors(fam_code)) {
            refresh_binomial_working();
            binomial_working.validate();
        }
    }

    void update_z() override
    {
        // Bounded Firth fits add scores directly to avoid dividing by tiny weights.
        if (firth_ && fglm::bounded_firth_predictors(fam_code))
            z = eta - offset;
        else
            GlmCommon::update_z();
    }

    void update_w() override
    {
        if (firth_ && fglm::bounded_firth_predictors(fam_code))
            w = binomial_working.weight.array().sqrt();
        else
            GlmCommon::update_w();
    }

    void update_dev_resids_dont_update_old() override
    {
        if (firth_ && fglm::bounded_firth_predictors(fam_code)) {
            refresh_binomial_working();
            dev = binomial_working.deviance;
        } else {
            GlmCommon::update_dev_resids_dont_update_old();
        }
        if (firth_) dev -= log_det_XtWX_;
    }

    void step_halve() override
    {
        firth_step_halved_ = true;
        GlmCommon::step_halve();
    }

    bool supports_decrement() const override { return !firth_; }
    bool failed() const override { return gamma_step_failed || firth_step_failed; }

    // For Firth, the convergence check on penalized deviance has a one-step
    // lag in the log|X'WX| term (we form log|X'W_{k-1} X| inside solve_wls
    // before updating beta to beta_k).  That lag can satisfy |Δdev| < tol
    // before the penalized score reaches zero.  Override converged() to test
    // the coefficient change ||Δβ||_∞ instead, which is the convergence
    // criterion every reference Firth implementation (logistf, brglm) uses.
    bool converged() override
    {
        if (firth_) {
            // A small change after a halved step is not evidence of a root of
            // the adjusted score: at the boundary of the valid region the
            // step is halved to nothing and the change is small wherever the
            // iteration stalls. Only an unhalved step counts.
            if (failed() || firth_step_limited || firth_step_halved_ ||
                (beta - beta_prev).cwiseAbs().maxCoeff() >= tol)
                return false;
            if (fam_code == fglm::FAM_GAMMA_LOG && gamma_adjustment.size() == nvars) {
                double phi = compute_firth_phi();
                Eigen::VectorXd score =
                    X.adjoint() * (weights.array() * (Y.array() / mu.array() - 1)).matrix() +
                    phi * gamma_adjustment;
                return information_solve(score).cwiseAbs().maxCoeff() < tol;
            }
            return true;
        }
        return GlmCommon::converged();
    }

    void run_step_halving(int& iter) override
    {
        if (!firth_) return GlmCommon::run_step_halving(iter);
        firth_step_limited = false;
        firth_step_halved_ = false;
        halving_exhausted_ = false;
        if (fglm::bounded_firth_predictors(fam_code)) {
            const Eigen::VectorXd delta = beta - beta_prev;
            const Eigen::VectorXd change = X * delta;
            const double fraction = fglm::firth_predictor_step_fraction(change, weights);
            if (!delta.allFinite() || !std::isfinite(fraction)) {
                firth_step_failed = true;
                restore_previous();
                return;
            }
            if (fraction < 1) {
                beta = beta_prev + fraction * delta;
                firth_step_limited = true;
                ++firth_step_reductions;
                update_eta();
                update_mu();
                update_dev_resids_dont_update_old();
            }
        }
        if (fam_code == fglm::FAM_GAMMA_LOG && (iter > 0 || gamma_initial_consistent) &&
            gamma_adjustment.size() == nvars) {
            // At fixed phi this objective has gradient -2 times the adjusted
            // coefficient score. Armijo decrease prevents large scoring
            // overshoots without imposing a joint penalized likelihood.
            const double quadratic = information_quadratic(beta - beta_prev);
            double fraction = 1;
            int halves = 0;
            while (true) {
                const double change =
                    dev - devold - 2 * gamma_step_phi * gamma_adjustment.dot(beta - beta_prev);
                const double rounding = 64 * std::numeric_limits<double>::epsilon() *
                                        (1 + std::abs(dev) + std::abs(devold));
                if (std::isfinite(dev) && valideta_check() && validmu_check() &&
                    change <= -0.2 * fraction * quadratic + rounding)
                    break;
                if (++halves > 50) {
                    gamma_step_failed = true;
                    restore_previous();
                    break;
                }
                step_halve();
                fraction *= 0.5;
                update_dev_resids_dont_update_old();
            }
            return;
        }
        // The log determinant in the Firth penalty lags by one iteration.
        // Only halve invalid steps, since penalized deviance can rise briefly.
        halve_steps(iter, false);
    }

    bool rows_valid(const Eigen::VectorXd& e, const std::vector<int>& idx)
    {
        const int k = idx.size();
        if (fam_code >= 0) {
            Eigen::ArrayXd s(k), m(k);
            for (int j = 0; j < k; ++j) s[j] = e[idx[j]];
            if (!fglm::valideta(fam_code, fam_params, s)) return false;
            fglm::linkinv(fam_code, fam_params, s, m);
            return fglm::validmu(fam_code, fam_params, m);
        }
        Rcpp::NumericVector s(k);
        for (int j = 0; j < k; ++j) s[j] = e[idx[j]];
        if (!Rcpp::as<bool>(valideta(s))) return false;
        Rcpp::NumericVector m = linkinv(s);
        return Rcpp::as<bool>(validmu(m));
    }

    bool boundary_eligible(int iter)
    {
        boundary_held = 0;
        // Maximum likelihood fits under the decrement rules, for families
        // with a bounded domain and a full-rank design, when the current eta
        // is X beta_prev + offset and valid. That holds after the first
        // iteration, and at the first iteration when the solver was started
        // from coefficients (a user-supplied start, or a warm start such as
        // each theta update of fastglm_nb()); it does not hold when the first
        // update is computed from the family's starting means.
        if (firth_ || conv_rule == 0 || !fglm::bounded_domain(fam_code) || get_rank() < nvars ||
            !beta.allFinite())
            return false;
        if (iter == 0) {
            if (!beta_prev.allFinite()) return false;
            const Eigen::VectorXd e0 = X * beta_prev + offset;
            const double scale = 1 + eta.cwiseAbs().maxCoeff();
            if (!((e0 - eta).cwiseAbs().maxCoeff() <= 1e-10 * scale)) return false;
            std::vector<int> all(nobs);
            for (int i = 0; i < nobs; ++i) all[i] = i;
            if (!rows_valid(eta, all)) return false;
        }
        return true;
    }

    void solve_boundary(const fglm::BlockSource& blocks)
    {
        fglm::RowValidity valid = [this](const Eigen::VectorXd& e, const std::vector<int>& idx) {
            return rows_valid(e, idx);
        };
        Eigen::VectorXd b = beta;
        int held = 0;
        if (fglm::boundary_step(blocks, nvars, beta_prev, b, valid, type == 2 || type == 3, held)) {
            beta = b;
            boundary_held = held;
        }
    }

public:
    void init_parms(const Eigen::Map<Eigen::VectorXd>& start_, const Eigen::Map<Eigen::VectorXd>& mu_,
                    const Eigen::Map<Eigen::VectorXd>& eta_) override
    {
        beta = start_;
        eta = eta_;
        binomial_current = false;
        mu = mu_;
        if (firth_ && fam_code == fglm::FAM_GAMMA_LOG) {
            const Eigen::VectorXd mapped = X * beta + offset;
            gamma_initial_consistent =
                (mapped - eta).cwiseAbs().maxCoeff() <=
                16 * std::numeric_limits<double>::epsilon() * (1 + eta.cwiseAbs().maxCoeff());
        }
        update_dev_resids();
        rank = nvars;
    }

    double get_log_det_XtWX() const { return log_det_XtWX_; }
    double get_bias_dispersion() { return compute_firth_phi(); }
    double get_binomial_deviance()
    {
        refresh_binomial_working();
        return binomial_working.deviance;
    }
};

#endif
