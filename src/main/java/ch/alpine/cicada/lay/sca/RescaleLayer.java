package ch.alpine.cicada.lay.sca;

import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.sca.Clip;

public class RescaleLayer extends SimpleElementwiseLayer {
  final Clip clip;

  public RescaleLayer(Clip clip) {
    this.clip = clip;
  }

  @Override
  public Scalar func(Scalar x) {
    return clip.rescale(x);
  }

  @Override
  protected Tensor back() {
    return inputCache; // FIXME
  }
}
