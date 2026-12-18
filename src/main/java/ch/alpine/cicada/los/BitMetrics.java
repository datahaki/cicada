// code by gemini, jph
package ch.alpine.cicada.los;

import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Flatten;

/** precision, recall, and f1 */
public record BitMetrics(int tp, int fp, int fn, Scalar precision, Scalar recall, Scalar f1) {
  public static BitMetrics of(Tensor prediction, Tensor target) {
    prediction.add(target);
    Tensor pred = Flatten.of(prediction);
    Tensor targ = Flatten.of(target);
    int tp = 0;
    int fp = 0;
    int fn = 0;
    int width = pred.length();
    for (int j = 0; j < width; ++j) {
      int p = Scalars.intValueExact(pred.Get(j));
      int t = Scalars.intValueExact(targ.Get(j));
      if (p == 1 && t == 1)
        ++tp;
      else //
      if (p == 1)
        ++fp;
      else //
      if (t == 1)
        ++fn;
    }
    Scalar precision = tp + fp == 0 ? RealScalar.ZERO : Rational.of(tp, tp + fp);
    Scalar recall = tp + fn == 0 ? RealScalar.ZERO : Rational.of(tp, tp + fn);
    int f1Denom = 2 * tp + fp + fn;
    Scalar f1 = f1Denom == 0 ? RealScalar.ZERO : Rational.of(2 * tp, f1Denom);
    return new BitMetrics(tp, fp, fn, precision, recall, f1);
  }
  // @Override
  // public final String toString() {
  // return MathematicaFormat.concise("BitMetrics", //
  // "tp=" + tp, //
  // "fp=" + fp, //
  // "fn=" + fn, //
  // "prec=" + SI.PERCENT.unitConvert(precision).maps(DecimalForm._1), //
  // "recall=" + SI.PERCENT.unitConvert(recall).maps(DecimalForm._1), //
  // "f1=" + SI.PERCENT.unitConvert(f1).maps(DecimalForm._1));
  // }
}
