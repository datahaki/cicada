// code by jph
package ch.alpine.cicada.mod;

import java.io.Serializable;

import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.los.LossFunction;

public record NetModel(NetLayer netLayer, LossFunction lossFunction) implements Serializable {
}
