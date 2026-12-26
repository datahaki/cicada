// code by jph
package ch.alpine.cicada.lay.sca;

import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Sign;

/** affine linear transformation */
public class RescaleLayer extends ElementwiseLayer {
  private final Clip clip;
  private final Scalar length;

  /** @param clip used to define min max range */
  public RescaleLayer(Clip clip) {
    this.clip = clip;
    length = clip.length();
    Sign.requirePositive(length);
  }

  private Scalar func(Scalar x) {
    return x.subtract(clip.min()).divide(length);
  }

  @Override
  public Tensor forward(Tensor x) {
    return x.maps(this::func);
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    return gradOutput.divide(length);
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("RescaleLayer", clip.min(), clip.max());
  }
}
