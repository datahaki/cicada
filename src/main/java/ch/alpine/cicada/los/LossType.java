// code by jph
package ch.alpine.cicada.los;

public enum LossType {
  SQUARED(SquaredErrorLoss.INSTANCE),
  HUBER_1(HuberLoss.of(1.0)),
  MEAN_ABSOLUTE(MeanAbsoluteError.INSTANCE),
  //
  ;

  public final LossFunction lossFunction;

  LossType(LossFunction lossFunction) {
    this.lossFunction = lossFunction;
  }
}
