// code by jph
package ch.alpine.cicada.lay.sca;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.sca.Clips;

class RescaleLayerTest {
  @Test
  void test() {
    RescaleLayer rescaleLayer = new RescaleLayer(Clips.interval(5, 10));
    assertEquals(rescaleLayer.forward(RealScalar.of(+5)), RealScalar.of(0));
    assertEquals(rescaleLayer.forward(RealScalar.of(10)), RealScalar.of(1));
  }
}
