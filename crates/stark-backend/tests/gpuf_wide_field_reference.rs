//! Research-only extension-field comparison. Same upstream hash and reference engine.
//! No production profile, recursive AIR, CUDA or post-quantum claim.
use std::{io::{Read, Write, Result}, time::Instant};

use openvm_stark_backend::{
    codec::{self, Decode, Encode, DecodableConfig, EncodableConfig},
    hasher::Hasher,
    interaction::LogUpSecurityParameters,
    p3_field::PrimeCharacteristicRing,
    p3_symmetric::{PaddingFreeSponge, TruncatedPermutation},
    proof::Proof,
    prover::{Coordinator, CpuColMajorBackend, ReferenceDevice},
    soundness::{self, SoundnessCalculator},
    test_utils::{FibFixture, InteractionsFixture11, TestFixture},
    transcript::duplex_sponge::DuplexSponge,
    StarkEngine, StarkProtocolConfig, SystemParams, WhirProximityStrategy,
};
use p3_baby_bear::{BabyBear, Poseidon2BabyBear, default_babybear_poseidon2_16};
use p3_field::extension::BinomialExtensionField;

type F = BabyBear;
type Digest = [F; 8];
type Perm = Poseidon2BabyBear<16>;
type Hash = Hasher<F, Digest, PaddingFreeSponge<Perm, 16, 8, 8>, TruncatedPermutation<Perm, 2, 8, 16>>;
type Transcript = DuplexSponge<F, Perm, 16, 8>;

macro_rules! candidate {
    ($config:ident, $engine:ident, $degree:literal, $test:ident, $strong:literal) => {
        #[derive(Clone, Debug)]
        struct $config {
            params: SystemParams,
            hasher: Hash,
        }
        impl StarkProtocolConfig for $config {
            type F = F;
            type EF = BinomialExtensionField<F, $degree>;
            type Digest = Digest;
            type Hasher = Hash;
            fn params(&self) -> &SystemParams { &self.params }
            fn hasher(&self) -> &Hash { &self.hasher }
        }
        impl EncodableConfig for $config {
            fn encode_base_field<W: Write>(v: &F, w: &mut W) -> Result<()> {
                codec::encode_prime_field32(v,w)
            }
            fn encode_extension_field<W: Write>(v: &Self::EF, w: &mut W) -> Result<()> {
                codec::encode_extension_field32::<F,_,_>(v,w)
            }
            fn encode_digest<W: Write>(v: &Digest, w: &mut W) -> Result<()> {
                Self::encode_base_field_iter(v.iter(),w)
            }
        }
        impl DecodableConfig for $config {
            fn decode_base_field<R: Read>(r: &mut R) -> Result<F> {
                codec::decode_prime_field32(r)
            }
            fn decode_extension_field<R: Read>(r: &mut R) -> Result<Self::EF> {
                codec::decode_extension_field32::<F,_,_>(r)
            }
            fn decode_digest<R: Read>(r: &mut R) -> Result<Digest> {
                let mut d = Digest::default();
                for v in &mut d { *v = Self::decode_base_field(r)?; }
                Ok(d)
            }
        }
        struct $engine { device: ReferenceDevice<$config> }
        impl StarkEngine for $engine {
            type SC = $config;
            type PB = CpuColMajorBackend<$config>;
            type PD = ReferenceDevice<$config>;
            type TS = Transcript;
            fn new(params: SystemParams) -> Self {
                let perm = default_babybear_poseidon2_16();
                let config = $config { params, hasher: Hash::new(
                    PaddingFreeSponge::new(perm.clone()), TruncatedPermutation::new(perm)) };
                Self { device: ReferenceDevice::new(config) }
            }
            fn config(&self) -> &$config { self.device.config() }
            fn device(&self) -> &Self::PD { &self.device }
            fn initial_transcript(&self) -> Transcript {
                Transcript::from(default_babybear_poseidon2_16())
            }
            fn prover_from_transcript(&self, ts: Transcript) -> Coordinator<Self::SC,Self::PB,Self::PD,Transcript> {
                Coordinator::new(CpuColMajorBackend::new(),self.device.clone(),ts)
            }
        }
        #[test]
        fn $test() {
            assert_eq!(<$config as StarkProtocolConfig>::D_EF,$degree);
            // Matched diagnostic target first; higher target second for D5/D8.
            for target in [100usize,$strong] {
                let params = SystemParams::new(
                    3,2,6,16,2,4,4,WhirProximityStrategy::UniqueDecoding,target+2,
                    LogUpSecurityParameters { max_interaction_count: 1<<16, log_max_message_length: 7, pow_bits: 4 },
                    4,4,3);
                let bound = SoundnessCalculator::calculate(&params,
                    soundness::base_field_order::<$config>(),soundness::challenge_field_bits::<$config>(),
                    1000,50,4,8,2000,16,14);
                assert!(bound.total_bits >= target as f64, "diagnostic bound below target: {:?}",bound);
                let engine = $engine::new(params);
                fn run<Fx: TestFixture<$config>>(fx: Fx, engine: &$engine, target: usize, bits: f64, name: &str) {
                    let start = Instant::now();
                    let (pk,vk) = fx.keygen(engine);
                    let keygen_ns = start.elapsed().as_nanos();
                    let start = Instant::now();
                    let proof = fx.prove(engine,&pk);
                    let prove_ns = start.elapsed().as_nanos();
                    let start = Instant::now();
                    engine.verify(&vk,&proof).expect("native verify");
                    let verify_ns = start.elapsed().as_nanos();
                    let bytes = proof.encode_to_vec().unwrap();
                    let decoded = Proof::<$config>::decode_from_bytes_using_vk(&vk.inner,&bytes).unwrap();
                    assert_eq!(decoded,proof);
                    assert_eq!(decoded.encode_to_vec().unwrap(),bytes);
                    engine.verify(&vk,&decoded).unwrap();
                    assert!(Proof::<$config>::decode_from_bytes_using_vk(&vk.inner,&bytes[..bytes.len()-1]).is_err());
                    let mut trailing = bytes.clone(); trailing.push(0);
                    assert!(Proof::<$config>::decode_from_bytes_using_vk(&vk.inner,&trailing).is_err());
                    let mut wrong = proof.clone();
                    wrong.whir_proof.final_poly[0] += <$config as StarkProtocolConfig>::EF::ONE;
                    assert!(engine.verify(&vk,&wrong).is_err());
                    let mut wrong = proof.clone();
                    wrong.whir_proof.initial_round_merkle_proofs[0][0][0][0] += F::ONE;
                    assert!(engine.verify(&vk,&wrong).is_err());
                    println!("GPUF_WIDE_NATIVE_VERIFIED degree={} target={target} fixture={name} bits={bits:.6} bytes={} keygen_ns={keygen_ns} prove_ns={prove_ns} verify_ns={verify_ns}",$degree,bytes.len());
                }
                run(FibFixture::new(1,2,64),&engine,target,bound.total_bits,"fib");
                run(InteractionsFixture11,&engine,target,bound.total_bits,"interactions");
                if target == $strong { break; }
            }
        }
    };
}
candidate!(Config4,Engine4,4,field4_control,100);
candidate!(Config5,Engine5,5,field5_reference,128);
candidate!(Config8,Engine8,8,field8_reference,144);
