// code by jph
package ch.alpine.cicada.lay.att;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.Random;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import ch.alpine.cicada.lay.NetLayers;
import ch.alpine.cicada.lay.TrainableNetLayer;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.chq.DeterminateTensorQ;
import ch.alpine.tensor.mat.Tolerance;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;

class MultiHeadSelfAttentionLayerTest {
  @ParameterizedTest
  @ValueSource(booleans = { false, true })
  void testInSync(boolean causal) {
    TrainableNetLayer l1 = MultiHeadSelfAttentionLayer.of(9, 2, 8, causal, false);
    TrainableNetLayer l2 = DeprMultiHeadSelfAttentionLayer.of(9, 2, 8, causal);
    NetLayers.initialize(l1, new Random(42));
    NetLayers.initialize(l2, new Random(42));
    Tensor x = RandomVariate.of(NormalDistribution.standard(), 11, 9);
    Tensor y1 = l1.forward(x);
    Tensor y2 = l2.forward(x);
    assertEquals(Dimensions.of(x), Dimensions.of(y1));
    Tolerance.CHOP.requireClose(y1, y2);
    Tensor b1 = l1.back(y1);
    Tensor b2 = l2.back(y2);
    Tolerance.CHOP.requireClose(b1, b2);
    DeterminateTensorQ.require(b1);
    DeterminateTensorQ.require(b2);
  }

  @ParameterizedTest
  @ValueSource(booleans = { false, true })
  void testInSyncBatch(boolean causal) {
    int d_model = 10;
    TrainableNetLayer l1 = MultiHeadSelfAttentionLayer.of(d_model, 2, 8, causal, false);
    TrainableNetLayer l2 = DeprMultiHeadSelfAttentionLayer.of(d_model, 2, 8, causal);
    NetLayers.initialize(l1, new Random(42));
    NetLayers.initialize(l2, new Random(42));
    Tensor x = RandomVariate.of(NormalDistribution.standard(), 20, 11, d_model);
    Tensor y1 = l1.forwardBatch(x);
    Tensor y2 = l2.forwardBatch(x);
    assertEquals(Dimensions.of(x), Dimensions.of(y1));
    Tolerance.CHOP.requireClose(y1, y2);
    Tensor b1 = l1.backBatch(y1);
    Tensor b2 = l2.backBatch(y2);
    Tolerance.CHOP.requireClose(b1, b2);
    DeterminateTensorQ.require(b1);
    DeterminateTensorQ.require(b2);
  }
}
