// code by jph
package ch.alpine.cicada.los;

import org.junit.jupiter.api.Test;

import ch.alpine.tensor.Tensors;

class BitMetricsTest {
  @Test
  void test() {
    BitMetrics.of(Tensors.empty(), Tensors.empty());
    BitMetrics bitMetrics = BitMetrics.of(Tensors.vector(1), Tensors.vector(1));
    bitMetrics.toString();
    // IO.println(bitMetrics);
  }
}
