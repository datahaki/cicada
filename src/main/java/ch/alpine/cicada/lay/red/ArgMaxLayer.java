// code by jph
package ch.alpine.cicada.lay.red;

import java.io.Serializable;

import ch.alpine.cicada.lay.SpecialTerminalLayer;
import ch.alpine.cicada.los.CrossEntropyLoss;
import ch.alpine.cicada.los.LossFunction;
import ch.alpine.cicada.los.ModifiedPredictionLoss;
import ch.alpine.extern.ArgMax;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.api.TensorUnaryOperator;

/** maps vector of probabilities to the ArgMax */
public class ArgMaxLayer implements SpecialTerminalLayer, Serializable {
  private static final TensorUnaryOperator FORWARD = x -> RealScalar.of(ArgMax.of(x));
  private transient Tensor probabilities;

  /** {@inheritDoc}
   * 
   * @param x required to be a vector
   * @return vector of length 1 with entry as non-negative integer */
  @Override
  public Tensor forward(Tensor x) {
    return FORWARD.apply(probabilities = x);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    return TensorMap.of(FORWARD, probabilities = X);
  }

  @Override
  public LossFunction lossFunction() {
    return new ModifiedPredictionLoss(CrossEntropyLoss.SCALAR) {
      @Override
      protected Tensor prediction() {
        return probabilities;
      }
    };
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    return gradOutput;
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    return gradOutput;
  }

  @Override
  public String toString() {
    return "ArgMaxLayer";
  }
}
