// code by jph
package ch.alpine.cicada.opt;

import java.io.Serializable;
import java.util.function.Function;

import ch.alpine.cicada.lay.NetLayer;

public interface NetOptimizerFactory extends Function<NetLayer, NetOptimizer>, Serializable {
}
