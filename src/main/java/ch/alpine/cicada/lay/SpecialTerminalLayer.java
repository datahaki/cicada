// code by jph
package ch.alpine.cicada.lay;

import ch.alpine.cicada.los.LossFunction;
import ch.alpine.cicada.mod.NetModel;

/** indicates that a {@link NetLayer} that is used
 * as a terminal layer
 * provides a LossFunction that may be used
 * in a {@link NetModel} */
public interface SpecialTerminalLayer extends NetLayer {
  /** @return instance of a loss function with access to
   * internals of net layer */
  LossFunction lossFunction();
}
