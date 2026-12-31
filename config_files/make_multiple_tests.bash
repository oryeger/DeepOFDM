#!/bin/bash

# Check for input file argument
if [ $# -ne 1 ]; then
  echo "Usage: $0 <input_file>"
  exit 1
fi

input_file=$1
base_name=$(basename "$input_file" .yaml)

cur_str=ices  # written as-is into every generated config's cur_str: (not swept - one value for the whole batch)

# ---------------- Parameters ----------------
# seeds=(17 41 58 123 912 1011 1806 3008 )
#seeds=(123)
#seeds=(123 17 41 58)
#seeds=(123 17 41 58 1505 1807 1011 1809 3008 1806)
#seeds=(1807 1806)
seeds=(17)
#seeds=(1807 1011)
#snrs=($(seq -5 40))
snrs=($(seq 0 35))
#snrs=(27)
#snrs=(36)
cfos=(0 0.15 0.2)
cfo_drift_vals=(0)
speed_vals=(2.5)

# Speed in m/s
# speed_vals=(0 10 20 30 40)

clip_percentage_in_tx_vals=(100)
use_film_vals=(False)

shuffle_vals=(False)
shuffle_augment_priors_vals=(False)

block_length_factor_vals=(3)

epochs_vals=(300)

escnn_dropout_vals=(0.0)
escnn_weight_decay_vals=(0.0)
learning_rate_vals=(5.0e-3)

escnn_load_freeze_vals=(
# 'all'
# 'first_conv_only'
# 'first_conv_and_scale_only'
   'escnn_two_layers'
# 'none'
)

pretrain_loss_vals=(
  'bce'
)

beta_balance_vals=(0)

tw_vals=(0.0)

tsyn_fallback_iters_vals=(1)

bp_iters_vals=(10)   # ekfbp/ekfbps/ekfbpc/ekfibp only: sum-product BP iterations, e.g. (1 3 10 30)

escnn_ekf_alpha_vals=(0.999)
escnn_ekf_r_scale_vals=(0.02)
escnn_ekf_sigma_q_vals=(0.01)
escnn_ekf_lmmse_crc_vals=(True)   # ekfcrc/ekfrb/ekfht/ekfhtp/sgdht only: True = labels also from LMMSE's CRC, False = ESCNN's CRC only (pilotless), e.g. (True False)
escnn_ekf_rb_thr_vals=(5)   # ekfrb only: |LDPC output LLR| above which a bit is used as a label


channel_drift_base_index_vals=(0)

# ekf.py only
weights_track_mode_vals=(
#   'ekf'
#  'ekfi1'
#  'ekfi2'
#  'ekfi3'
#  'ekfi4'
#  'ekfi5'
#  'ekfi4s'
#  'ekfi4m'
#   'sgdsyn'
#   'sgdbce'
#  'ekfbps'
#  'ekfbpc'
#  'ekfi'
#  'ekfit'
  'ekfis'
#  'ekfbp'
#  'ekfcrc'
#  'ekfrb'
#  'ekfht'
#  'ekfhtp'
#  'sgdbcei'
#  'sgdsbp'
#  'sgdht'
#   'sgdis'
  'notrack'
)
calib_slots_per_group_vals=(1)

load_escnn_weights_snr_max_override_vals=(
  'null'
#  25
)


increase_prime_modulation_vals=(False)
spatial_correlation_vals=('low')

batch_size_vals=(-1)

which_augment_vals=(
  'NO_AUGMENT'
)

channel_model_vals=('C')
kernel_size_vals=(3)
scale_input_vals=(True)  # ESCNN element-wise scale. False -> _noSc in the evaluate.py / ekf.py file names, True -> no token

pilot_size_vals=(40000)  # writes pilot_size: only. evaluate.py reads it as its own pilot region and derives data_size from it (unless data_size is set >0 elsewhere in the base config); ekf.py reads this same pilot_size as its whole run-length budget, since every slot there is a pilot. data_size: is deliberately left untouched by this script.
mcs_vals=(5)
override_noise_var_vals=(False)

mod_pilot_vals=(-1)
n_users_vals=(1)
n_ants_vals=(1)
num_res_vals=(24)
make_64QAM_16QAM_percentage_vals=(0)

# --------------------------------------------
total_count=0
all_config_files=()

for seed in "${seeds[@]}"; do
  for cfo in "${cfos[@]}"; do
    echo "Generating configs for seed=$seed, cfo=$cfo"

    for cfo_drift in "${cfo_drift_vals[@]}"; do

    for speed in "${speed_vals[@]}"; do
      speedtag="spd${speed}"

      for clip in "${clip_percentage_in_tx_vals[@]}"; do
        for use_film in "${use_film_vals[@]}"; do
          for shuffle in "${shuffle_vals[@]}"; do
            for shuffle_augment_priors in "${shuffle_augment_priors_vals[@]}"; do
              for block_length_factor in "${block_length_factor_vals[@]}"; do
                for which_aug in "${which_augment_vals[@]}"; do
                  for scale_input in "${scale_input_vals[@]}"; do

                    [[ "$scale_input" == True ]] && estag="es1" || estag="es0"
                    [[ "$shuffle" == True ]] && shtag="sh1" || shtag="sh0"
                    [[ "$shuffle_augment_priors" == True ]] && saptag="sap1" || saptag="sap0"
                    blftag="blf${block_length_factor}"

                    for override_noise_var in "${override_noise_var_vals[@]}"; do
                      [[ "$override_noise_var" == True ]] && ovtag="ov1" || ovtag="ov0"

                      for channel in "${channel_model_vals[@]}"; do
                        for spatial_corr in "${spatial_correlation_vals[@]}"; do

                          case "$spatial_corr" in
                            none)     sctag="sc0" ;;
                            medium)   sctag="scM" ;;
                            medium_a) sctag="scMA" ;;
                            high)     sctag="scH" ;;
                            *)        sctag="sc${spatial_corr}" ;;
                          esac

                          [[ "$use_film" == True ]] && uf="f1" || uf="f0"
                          ttag="CM${channel}"

                          case "$which_aug" in
                            NO_AUGMENT)      aug="NOAUG" ;;
                            AUGMENT_LMMSE)   aug="LMMSE" ;;
                            AUGMENT_DEEPRX)  aug="DEEPRX" ;;
                            AUGMENT_SPHERE)  aug="SPHERE" ;;
                            AUGMENT_DEEPSIC) aug="DEEPSIC" ;;
                            ONLY_DEEPSIC)    aug="ONLYDSIC" ;;
                            *)
                              echo "ERROR: Unknown which_augment: $which_aug" >&2
                              exit 1
                              ;;
                          esac

                          for kernel_size in "${kernel_size_vals[@]}"; do
                            ktag="k${kernel_size}"

                            for pilot_size in "${pilot_size_vals[@]}"; do
                              if [[ "$pilot_size" -eq 1000 ]]; then
                                ptag="p1k"
                              elif [[ "$pilot_size" -eq 5000 ]]; then
                                ptag="p5k"
                              elif [[ "$pilot_size" -eq 10000 ]]; then
                                ptag="p10k"
                              elif [[ "$pilot_size" -eq 20000 ]]; then
                                ptag="p20k"
                              elif [[ "$pilot_size" -eq 40000 ]]; then
                                ptag="p40k"
                              elif [[ "$pilot_size" -eq 100000 ]]; then
                                ptag="p100k"
                              else
                                ptag="p${pilot_size}"
                              fi

                              for mcs in "${mcs_vals[@]}"; do
                                mtag="m${mcs}"

                                for n_users in "${n_users_vals[@]}"; do
                                  utag="u${n_users}"

                                  for n_ants in "${n_ants_vals[@]}"; do
                                    natag="ant${n_ants}"

                                  for num_res in "${num_res_vals[@]}"; do
                                    nrtag="nr${num_res}"

                                    for mix_pct in "${make_64QAM_16QAM_percentage_vals[@]}"; do
                                      mixtag="mix${mix_pct}"

                                      for mod_pilot in "${mod_pilot_vals[@]}"; do
                                        if [[ "$mod_pilot" -lt 0 ]]; then
                                          mptag="mpm${mod_pilot#-}"
                                        else
                                          mptag="mp${mod_pilot}"
                                        fi

                                        for ipm_val in "${increase_prime_modulation_vals[@]}"; do
                                          [[ "$ipm_val" == True ]] && ipm_tag="ipm1" || ipm_tag="ipm0"

                                          for batch_size in "${batch_size_vals[@]}"; do
                                            bstag="bs${batch_size}"

                                            for epochs in "${epochs_vals[@]}"; do
                                              etag="ep${epochs}"

                                              for escnn_dropout in "${escnn_dropout_vals[@]}"; do
                                                if [[ "$escnn_dropout" == "0.0" ]]; then
                                                  drtag="dr0p0"
                                                elif [[ "$escnn_dropout" == "0.3" ]]; then
                                                  drtag="dr0p3"
                                                else
                                                  drtag="dr${escnn_dropout//./p}"
                                                fi

                                                for escnn_weight_decay in "${escnn_weight_decay_vals[@]}"; do
                                                  case "$escnn_weight_decay" in
                                                    0.0)  wdtag="wd0p0" ;;
                                                    1e-3) wdtag="wd1em3" ;;
                                                    *)    wdtag="wd${escnn_weight_decay//./p}" ;;
                                                  esac

                                                  for learning_rate in "${learning_rate_vals[@]}"; do
                                                    case "$learning_rate" in
                                                      5.0e-3) lrtag="lr5em3" ;;
                                                      5.0e-4) lrtag="lr5em4" ;;
                                                      *)      lrtag="lr${learning_rate//./p}" ;;
                                                    esac

                                                    for escnn_load_freeze in "${escnn_load_freeze_vals[@]}"; do
                                                      case "$escnn_load_freeze" in
                                                        none)           freeze_tag="frnone" ;;
                                                        scale)          freeze_tag="frscale" ;;
                                                        first_conv)     freeze_tag="frfc1" ;;
                                                        second_conv)    freeze_tag="frfc2" ;;
                                                        escnn_two_layers) freeze_tag="fr2l" ;;
                                                        last_conv)      freeze_tag="frfc3" ;;
                                                        all)            freeze_tag="frall" ;;
                                                        scale_only)     freeze_tag="frscaleo" ;;
                                                        last_conv_only) freeze_tag="frfc3o" ;;
                                                        first_conv_only) freeze_tag="frfc1o" ;;
                                                        first_conv_and_scale_only) freeze_tag="frfc1so" ;;
                                                        *)
                                                          echo "ERROR: Unknown escnn_load_freeze: $escnn_load_freeze" >&2
                                                          exit 1
                                                          ;;
                                                      esac

                                                      for pretrain_loss in "${pretrain_loss_vals[@]}"; do
                                                        case "$pretrain_loss" in
                                                          gfmi) tltag="tlgf" ;;
                                                          bce)  tltag="tlbce" ;;
                                                          tent) tltag="tltent" ;;
                                                          tsyn) tltag="tltsyn" ;;
                                                          *)
                                                            echo "ERROR: Unknown pretrain_loss: $pretrain_loss" >&2
                                                            exit 1
                                                            ;;
                                                        esac

                                                        for beta_balance in "${beta_balance_vals[@]}"; do
                                                          bbtag="bb${beta_balance//./p}"

                                                          for tw in "${tw_vals[@]}"; do
                                                            twtag="tw${tw//./p}"

                                                            for tsyn_fallback_iters in "${tsyn_fallback_iters_vals[@]}"; do
                                                              tftag="tf${tsyn_fallback_iters}"

                                                              for escnn_ekf_r_scale in "${escnn_ekf_r_scale_vals[@]}"; do
                                                                rstag="rs${escnn_ekf_r_scale//./p}"

                                                                for escnn_ekf_alpha in "${escnn_ekf_alpha_vals[@]}"; do
                                                                  alphatag="a${escnn_ekf_alpha//./p}"

                                                                  for escnn_ekf_sigma_q in "${escnn_ekf_sigma_q_vals[@]}"; do
                                                                  sqtag="sq${escnn_ekf_sigma_q//./p}"

                                                                  for channel_drift_base_index in "${channel_drift_base_index_vals[@]}"; do
                                                                    cditag="cdi${channel_drift_base_index}"

                                                                    for weights_track_mode in "${weights_track_mode_vals[@]}"; do
                                                                      trktag="trk${weights_track_mode}"

                                                                      for calib_slots_per_group in "${calib_slots_per_group_vals[@]}"; do
                                                                        csgtag="csg${calib_slots_per_group}"

                                                                        for snr_max_ov in "${load_escnn_weights_snr_max_override_vals[@]}"; do
                                                                          smxtag="smx${snr_max_ov}"

                                                                        for bp_iters in "${bp_iters_vals[@]}"; do
                                                                          bpitag="bpi${bp_iters}"

                                                                        for escnn_ekf_lmmse_crc in "${escnn_ekf_lmmse_crc_vals[@]}"; do
                                                                        for escnn_ekf_rb_thr in "${escnn_ekf_rb_thr_vals[@]}"; do
                                                                          rbtag="lc${escnn_ekf_lmmse_crc:0:1}_rbt${escnn_ekf_rb_thr//./p}"

                                                                        for snr in "${snrs[@]}"; do

                                                                      out_file="${base_name}_cfo${cfo}_cd${cfo_drift//./p}_${speedtag}_clip${clip}_${uf}_${aug}_${ttag}_${sctag}_${ktag}_${ptag}_${mtag}_${utag}_${natag}_${nrtag}_${mptag}_${mixtag}_${ipm_tag}_${bstag}_${etag}_${drtag}_${wdtag}_${lrtag}_${freeze_tag}_${shtag}_${saptag}_${blftag}_${ovtag}_${estag}_${nlltag}_${tltag}_${bbtag}_${twtag}_${tftag}_${rstag}_${alphatag}_${sqtag}_${cditag}_${trktag}_${csgtag}_${smxtag}_${bpitag}_${rbtag}_s${seed}_snr${snr}.yaml"

                                                                      sed -e "s/^cur_str:.*/cur_str: $cur_str/" \
                                                                          -e "s/^channel_seed:.*/channel_seed: $seed/" \
                                                                          -e "s/^snr:.*/snr: $snr/" \
                                                                          -e "s/^cfo:.*/cfo: $cfo/" \
                                                          -e "s/^cfo_drift:.*/cfo_drift: $cfo_drift/" \
                                                                          -e "s/^speed:.*/speed: $speed/" \
                                                                          -e "s/^clip_percentage_in_tx:.*/clip_percentage_in_tx: $clip/" \
                                                                          -e "s/^use_film:.*/use_film: $use_film/" \
                                                                          -e "s/^shuffle:.*/shuffle: $shuffle/" \
                                                                          -e "s/^shuffle_augment_priors:.*/shuffle_augment_priors: $shuffle_augment_priors/" \
                                                                          -e "s/^block_length_factor:.*/block_length_factor: $block_length_factor/" \
                                                                          -e "s/^which_augment:.*/which_augment: '$which_aug'/" \
                                                                          -e "s/^channel_model:.*/channel_model: '$channel'/" \
                                                                          -e "s/^spatial_correlation:.*/spatial_correlation: '$spatial_corr'/" \
                                                                          -e "s/^kernel_size:.*/kernel_size: $kernel_size/" \
                                                                          -e "s/^scale_input:.*/scale_input: $scale_input/" \
                                                                          -e "s/^pilot_size:.*/pilot_size: $pilot_size/" \
                                                                          -e "s/^mcs:.*/mcs: $mcs/" \
                                                                          -e "s/^n_users:.*/n_users: $n_users/" \
                                                                          -e "s/^n_ants:.*/n_ants: $n_ants/" \
                                                                          -e "s/^num_res:.*/num_res: $num_res/" \
                                                                          -e "s/^mod_pilot:.*/mod_pilot: $mod_pilot/" \
                                                                          -e "s/^make_64QAM_16QAM_percentage:.*/make_64QAM_16QAM_percentage: $mix_pct/" \
                                                                          -e "s/^override_noise_var:.*/override_noise_var: $override_noise_var/" \
                                                                          -e "s/^increase_prime_modulation:.*/increase_prime_modulation: $ipm_val/" \
                                                                          -e "s/^batch_size:.*/batch_size: $batch_size/" \
                                                                          -e "s/^epochs:.*/epochs: $epochs/" \
                                                                          -e "s/^escnn_dropout:.*/escnn_dropout: $escnn_dropout/" \
                                                                          -e "s/^escnn_weight_decay:.*/escnn_weight_decay: $escnn_weight_decay/" \
                                                                          -e "s/^learning_rate:.*/learning_rate: $learning_rate/" \
                                                                          -e "s/^escnn_load_freeze:.*/escnn_load_freeze: '$escnn_load_freeze'/" \
                                                                          -e "s/^pretrain_loss:.*/pretrain_loss: '$pretrain_loss'/" \
                                                                          -e "s/^beta_balance:.*/beta_balance: $beta_balance/" \
                                                                          -e "s/^tw:.*/tw: $tw/" \
                                                                          -e "s/^tsyn_fallback_iters:.*/tsyn_fallback_iters: $tsyn_fallback_iters/" \
                                                                          -e "s/^escnn_ekf_r_scale:.*/escnn_ekf_r_scale: $escnn_ekf_r_scale/" \
                                                                          -e "s/^escnn_ekf_alpha:.*/escnn_ekf_alpha: $escnn_ekf_alpha/" \
                                                                          -e "s/^escnn_ekf_sigma_q:.*/escnn_ekf_sigma_q: $escnn_ekf_sigma_q/" \
                                                                          -e "s/^channel_drift_base_index:.*/channel_drift_base_index: $channel_drift_base_index/" \
                                                                          -e "s/^weights_track_mode:.*/weights_track_mode: '$weights_track_mode'/" \
                                                                          -e "s/^calib_slots_per_group:.*/calib_slots_per_group: $calib_slots_per_group/" \
                                                                          -e "s/^bp_iters:.*/bp_iters: $bp_iters/" \
                                                                          -e "s/^escnn_ekf_lmmse_crc:.*/escnn_ekf_lmmse_crc: $escnn_ekf_lmmse_crc/" \
                                                                          -e "s/^escnn_ekf_rb_thr:.*/escnn_ekf_rb_thr: $escnn_ekf_rb_thr/" \
                                                                          -e "s/^load_escnn_weights_snr_max_override:.*/load_escnn_weights_snr_max_override: $snr_max_ov/" \
                                                                          "$input_file" > "$out_file"

                                                                      grep -q "^bp_iters:" "$out_file" || echo "bp_iters: $bp_iters" >> "$out_file"
                                                                      grep -q "^escnn_ekf_lmmse_crc:" "$out_file" || echo "escnn_ekf_lmmse_crc: $escnn_ekf_lmmse_crc" >> "$out_file"
                                                                      grep -q "^escnn_ekf_rb_thr:" "$out_file" || echo "escnn_ekf_rb_thr: $escnn_ekf_rb_thr" >> "$out_file"
                                                                      all_config_files+=("$out_file")
                                                                      ((total_count++))
                                                                        done  # snr
                                                                        done  # escnn_ekf_rb_thr
                                                                        done  # escnn_ekf_lmmse_crc
                                                                        done  # bp_iters
                                                                        done  # snr_max_ov
                                                                      done  # calib_slots_per_group
                                                                    done  # weights_track_mode
                                                                  done  # channel_drift_base_index
                                                                  done  # escnn_ekf_sigma_q
                                                                done  # escnn_ekf_alpha
                                                              done  # escnn_ekf_r_scale
                                                            done  # tsyn_fallback_iters
                                                          done  # tw
                                                        done  # beta_balance
                                                      done  # pretrain_loss
                                                    done
                                                  done
                                                done
                                              done
                                            done
                                          done
                                        done
                                      done
                                    done
                                  done
                                  done  # n_ants
                                done
                              done
                            done
                          done
                        done
                      done
                    done
                  done
                done
              done
            done
          done
        done
      done
    done  # speed

    done  # cfo_drift

    echo "Finished seed=$seed cfo=$cfo"
  done
done

quoted_files=()
for f in "${all_config_files[@]}"; do
  quoted_files+=("\"$f\"")
done

config_line="config_files=(${quoted_files[*]})"
echo "$config_line"

echo "Total configs generated: $total_count"

# ---------------- Print what this batch sweeps over ----------------
# Every parameter array with more than one value: seeds, snrs, cfos and all *_vals arrays
# (found automatically, so a newly added *_vals array is included without touching this).
echo "Sweeping over:"
n_swept=0
for name in seeds snrs cfos $(compgen -A variable | grep '_vals$'); do
  declare -n vals_ref="$name"
  if (( ${#vals_ref[@]} > 1 )); then
    echo "  ${name%_vals} (${#vals_ref[@]} values): ${vals_ref[*]}"
    n_swept=$((n_swept + 1))
  fi
  unset -n vals_ref
done
(( n_swept == 0 )) && echo "  nothing (one value for every parameter)"
echo "cur_str: $cur_str"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------- Archive this generator script + its input config ----------------
# Snapshot both the script itself (not the generated configs) and the base yaml it read,
# under the same <date>_<time>_<cur_str> naming the CSVs use, so a past batch's exact
# parameter sweep AND base config stay reconstructable after this file's Parameters
# section (or the base yaml) get edited for the next run.
archive_dir="$script_dir/archive"
mkdir -p "$archive_dir"
archive_ts="$(date +%Y%m%d_%H%M)"
archive_script="$archive_dir/${archive_ts}_make_${cur_str}.bash"
archive_yaml="$archive_dir/${archive_ts}_mult_${cur_str}.yaml"
cp "${BASH_SOURCE[0]}" "$archive_script"
cp "$input_file" "$archive_yaml"
echo "Archived generator script to $archive_script"
echo "Archived input config to $archive_yaml"

# ---------------- Keep the last generated config as Scratchpad/last_conf.yaml ----------------
# On the server; last_conf.bat (run on the Windows PC) copies it to C:\Projects\Scratchpad.
last_conf="$script_dir/../../Scratchpad/last_conf.yaml"
if (( total_count > 0 )) && cp "${all_config_files[-1]}" "$last_conf"; then
  echo "Copied last config (${all_config_files[-1]}) to $(realpath "$last_conf")"
else
  echo "WARNING: last_conf.yaml was not updated" >&2
fi

# ---------------- Auto-update run_escnn_batch.bash ----------------
"$script_dir/../replace_config_line.bash" "$config_line"
