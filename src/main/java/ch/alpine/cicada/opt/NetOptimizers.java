// code by jph
package ch.alpine.cicada.opt;

import java.util.stream.DoubleStream;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;

public enum NetOptimizers {
  SIMPLE {
    @Override
    public NetOptimizerFactory with(Scalar eta, Scalar... scalars) {
      return netLayer -> new GradientDescentOptimizer(netLayer, eta);
    }
  },
  MOMENT {
    @Override
    public NetOptimizerFactory with(Scalar eta, Scalar... scalars) {
      Scalar beta = 1 <= scalars.length ? scalars[0] : RealScalar.of(0.9);
      return netLayer -> new MomentumOptimizer(netLayer, true, eta, beta);
    }
  },
  MOMENT_W {
    @Override
    public NetOptimizerFactory with(Scalar eta, Scalar... scalars) {
      Scalar beta = 1 <= scalars.length ? scalars[0] : RealScalar.of(0.9);
      return netLayer -> new MomentumOptimizer(netLayer, false, eta, beta);
    }
  },
  ADAM {
    @Override
    public NetOptimizerFactory with(Scalar eta, Scalar... scalars) {
      Scalar beta1 = 1 <= scalars.length ? scalars[0] : RealScalar.of(0.9);
      Scalar beta2 = 2 <= scalars.length ? scalars[1] : RealScalar.of(0.999);
      return netLayer -> new AdamOptimizer(netLayer, true, eta, beta1, beta2);
    }
  },
  /** possible values are
   * 0.003, 0.9, 0.99
   * 0.001, 0.9, 0.999 */
  ADAM_W {
    @Override
    public NetOptimizerFactory with(Scalar eta, Scalar... scalars) {
      Scalar beta1 = 1 <= scalars.length ? scalars[0] : RealScalar.of(0.9);
      Scalar beta2 = 2 <= scalars.length ? scalars[1] : RealScalar.of(0.999);
      return netLayer -> new AdamOptimizer(netLayer, false, eta, beta1, beta2);
    }
  };

  /** @param eta
   * @param scalars
   * @return */
  public abstract NetOptimizerFactory with(Scalar eta, Scalar... scalars);

  public final NetOptimizerFactory with(double eta, double... scalars) {
    return with(RealScalar.of(eta), DoubleStream.of(scalars).mapToObj(RealScalar::of).toArray(Scalar[]::new));
  }
}
