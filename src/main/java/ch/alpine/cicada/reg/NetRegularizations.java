// code by jph
package ch.alpine.cicada.reg;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;

public enum NetRegularizations {
  ;
  /** @param lambda
   * @return */
  public static NetRegularization l2(Scalar lambda) {
    return Scalars.isZero(lambda) //
        ? NoRegularization.INSTANCE
        : new L2Regularization(lambda);
  }

  /** @param number
   * @return */
  public static NetRegularization l2(Number number) {
    return l2(RealScalar.of(number));
  }

  /** @param lambda
   * @return */
  public static NetRegularization l1(Scalar lambda) {
    return Scalars.isZero(lambda) //
        ? NoRegularization.INSTANCE
        : new L1Regularization(lambda);
  }

  /** @param number
   * @return */
  public static NetRegularization l1(Number number) {
    return l1(RealScalar.of(number));
  }

  /** @param l1
   * @param l2
   * @return */
  public static NetRegularization create(Scalar l1, Scalar l2) {
    if (Scalars.isZero(l2))
      return l1(l1);
    if (Scalars.isZero(l1))
      return l2(l2);
    return new ElasticRegularization(l1, l2);
  }
}
