// code by jph
package ch.alpine.cicada.lay.emb;

import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.SlicedLayer;
import ch.alpine.tensor.Tensor;

/** layer used to preserve part of some input while other parts
 * are subject to more advanced embedding
 * 
 * @see SlicedLayer */
public enum IdentityLayer implements NetLayer {
  INSTANCE;

  @Override
  public Tensor forward(Tensor x) {
    return x;
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    return X;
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
    return "IdentityLayer";
  }
}
