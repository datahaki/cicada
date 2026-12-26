// code by gemini
package ch.alpine.cicada.los;

import java.io.Serializable;

import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Flatten;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.red.Total;
import ch.alpine.tensor.sca.Abs;
import ch.alpine.tensor.sca.Sign;

public final class HuberLoss implements LossFunction, Serializable {
  public static LossFunction of(Scalar delta) {
    return new HuberLoss(delta);
  }

  public static LossFunction of(Number delta) {
    return new HuberLoss(RealScalar.of(delta));
  }

  private final Scalar delta;
  private final Scalar halfDeltaSquared;

  private HuberLoss(Scalar delta) {
    Sign.requirePositive(delta);
    this.delta = delta;
    this.halfDeltaSquared = delta.multiply(delta).multiply(Rational.HALF);
  }

  /** @param prediction tensor of shape [d_1, ..., d_k] (arbitrary rank, e.g. scalar, vector, or matrix)
   * @param target tensor of the same shape [d_1, ..., d_k] as prediction */
  @Override
  public NetLoss compute(Tensor prediction, Tensor target) {
    return fromError(prediction.subtract(target), RealScalar.ONE);
  }

  /** @param prediction batched tensor of shape [B, d_1, ..., d_k], where B = error.length() is the batch size
   * @param target batched tensor of the same shape [B, d_1, ..., d_k] as prediction */
  @Override
  public NetLoss computeBatch(Tensor prediction, Tensor target) {
    Tensor error = prediction.subtract(target);
    return fromError(error, Rational.of(1, error.length()));
  }

  /** @param error residual tensor of shape [B, d_1, ..., d_k] for batch mode or [d_1, ..., d_k] for single-sample mode
   * @param scale scalar multiplier: 1 for single-sample mode, 1/B for batch mean (where B is the leading dimension) */
  private NetLoss fromError(Tensor error, Scalar scale) {
    // Flattens all dimensions to a 1D vector so Total.ofVector can sum across arbitrary ranks.
    Tensor lossEntries = Flatten.of(error.maps(this::elementLoss));
    Tensor gradient = error.maps(this::elementGradient);
    return new NetLoss(Total.ofVector(lossEntries).multiply(scale), gradient.multiply(scale));
  }

  /** @param entry scalar leaf tensor (rank 0) representing a single residual e = prediction - target */
  private Scalar elementLoss(Tensor entry) {
    Scalar e = (Scalar) entry;
    Scalar absE = Abs.FUNCTION.apply(e);
    return Scalars.lessThan(delta, absE) //
        ? delta.multiply(absE).subtract(halfDeltaSquared)
        : e.multiply(e).multiply(Rational.HALF);
  }

  /** @param entry scalar leaf tensor (rank 0) representing a single residual e = prediction - target */
  private Scalar elementGradient(Tensor entry) {
    Scalar e = (Scalar) entry;
    return Scalars.lessThan(delta, Abs.FUNCTION.apply(e)) //
        ? delta.multiply(Sign.FUNCTION.apply(e))
        : e;
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("HuberLoss", delta);
  }
}
