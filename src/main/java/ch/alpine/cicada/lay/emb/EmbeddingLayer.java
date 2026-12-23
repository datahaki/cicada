// code by jph
package ch.alpine.cicada.lay.emb;

import java.util.List;
import java.util.random.RandomGenerator;

import ch.alpine.cicada.lay.AbstractTrainableNetLayer;
import ch.alpine.extern.Integers;
import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;

/** Embeds integers between 0 and (v-1) into a continuous vector space of dimension d.
 * 
 * Backpropagation stops at the embedding layer!
 * 
 * inspired by
 * <a href="https://reference.wolfram.com/language/ref/EmbeddingLayer.html">EmbeddingLayer</a> */
public class EmbeddingLayer extends AbstractTrainableNetLayer {
  private Tensor W;
  /** Dimensions: d_in, or batch_size x d_in */
  private transient Tensor inputCache;
  /** Dimensions: d_in x d_out */
  private transient Tensor gW;

  /** The weight matrix has Dimensions [v x d]
   * 
   * Careful:
   * the input arguments are swapped compared to Mathematica::EmbeddingLayer
   * 
   * @param v vocabulary size (total number of unique tokens)
   * @param d embedding dimension */
  public EmbeddingLayer(int v, int d) {
    Integers.requirePositive(v);
    Integers.requirePositive(d);
    W = ConstantArray.of(DoubleScalar.INDETERMINATE, v, d);
  }

  @Override
  public Tensor forward(Tensor x) {
    inputCache = x;
    return x.maps(s -> W.ref(Scalars.intValueExact(s)));
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    inputCache = X;
    return X.maps(s -> W.ref(Scalars.intValueExact(s)));
  }

  private void contrib(Tensor gradOutput, Tensor input) {
    if (input instanceof Scalar scalar)
      gW.set(gradOutput::add, scalar.number().intValue());
    else {
      int length = input.length();
      for (int i = 0; i < length; ++i)
        contrib(gradOutput.ref(i), input.ref(i));
    }
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    gW = W.maps(Scalar::zero);
    contrib(gradOutput, inputCache);
    return Tensors.unmodifiableEmpty();
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    gW = W.maps(Scalar::zero);
    contrib(gradOutput, inputCache);
    return ConstantArray.of(Tensors.unmodifiableEmpty(), gradOutput.length());
  }

  @Override
  public void initialize(RandomGenerator randomGenerator) {
    List<Integer> dims = Dimensions.of(W);
    int d = dims.get(1);
    Distribution distribution = NormalDistribution.of(RealScalar.ZERO, Rational.of(1, d));
    W = RandomVariate.of(distribution, randomGenerator, dims);
  }

  @Override
  public Tensor parameters() {
    return W;
  }

  @Override
  public Tensor gradient(boolean decayInLoss) {
    Tensor regGrad = netRegularization.gradient(decayInLoss, parameters());
    return gW.add(regGrad);
  }

  @Override
  public void step(Tensor delta, boolean decayInLoss, Scalar eta) {
    Tensor dW = netRegularization.addSneakDecay(delta, decayInLoss, W);
    Scalar eta_negate = eta.negate();
    W = W.add(dW.multiply(eta_negate));
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("EmbeddingLayer", Dimensions.of(W), netRegularization);
  }
}
