-- Piranha cluster, VHDL-2008 port of shared/rtl/piranha_cluster.v.
-- Faithful translation for GHDL; Verilog remains reference RTL.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity piranha_cluster is
  generic (
    NTILE : natural := 4;
    LANES : natural := 16;
    WDEPTH : natural := 512;
    ADEPTH : natural := 128;
    CLUSTER_X : natural := 0;
    CLUSTER_Y : natural := 0
  );
  port (
    clk : in std_logic;
    rst : in std_logic;
    desc_valid : in std_logic;
    desc_ready : out std_logic;
    desc : in std_logic_vector(255 downto 0);
    desc_done : out std_logic;
    desc_event : out std_logic_vector(7 downto 0);
    mem_req_valid : out std_logic;
    mem_req_ready : in std_logic;
    mem_req_addr : out std_logic_vector(63 downto 0);
    mem_rsp_valid : in std_logic;
    mem_rsp_data : in std_logic_vector(63 downto 0);
    defect_mask_in : in std_logic_vector(NTILE-1 downto 0);
    tile_busy : out std_logic_vector(NTILE-1 downto 0);
    barrier_epoch : out std_logic_vector(15 downto 0);
    barrier_done : out std_logic;
    reduce_result : out signed(31 downto 0);
    acc_tile_sel : in std_logic_vector(2 downto 0);
    acc_batch_sel : in std_logic_vector(2 downto 0);
    acc_out : out signed(31 downto 0);
    mesh_in_valid : in std_logic;
    mesh_in_ready : out std_logic;
    mesh_in_data : in std_logic_vector(31 downto 0);
    mesh_out_valid : out std_logic;
    mesh_out_ready : in std_logic;
    mesh_out_data : out std_logic_vector(31 downto 0);
    mode_prefill : out std_logic;
    mode_weight_stationary : out std_logic;
    kv_base : out std_logic_vector(63 downto 0);
    active_expert : out std_logic_vector(7 downto 0)
  );
end entity;

architecture rtl of piranha_cluster is
  constant OP_DMA_W : std_logic_vector(7 downto 0) := x"01";
  constant OP_DMA_A : std_logic_vector(7 downto 0) := x"02";
  constant OP_RUN : std_logic_vector(7 downto 0) := x"03";
  constant OP_BARRIER : std_logic_vector(7 downto 0) := x"04";
  constant OP_REDUCE : std_logic_vector(7 downto 0) := x"05";
  constant OP_CFG : std_logic_vector(7 downto 0) := x"06";

  signal d_op : std_logic_vector(7 downto 0);
  signal d_mask : std_logic_vector(7 downto 0);
  signal d_len : std_logic_vector(15 downto 0);
  signal d_dst : std_logic_vector(31 downto 0);
  signal d_src : std_logic_vector(63 downto 0);
  signal d_event : std_logic_vector(7 downto 0);
  signal d_expert : std_logic_vector(7 downto 0);
  signal d_batch : std_logic_vector(7 downto 0);
  signal d_flags : std_logic_vector(7 downto 0);
  signal d_aux : std_logic_vector(63 downto 0);

  type expert_mask_t is array (0 to 15) of std_logic_vector(7 downto 0);
  signal expert_mask : expert_mask_t := (others => (others => '0'));
  signal expert_valid : std_logic_vector(15 downto 0) := (others => '0');

  signal tile_start : std_logic_vector(NTILE-1 downto 0) := (others => '0');
  signal tile_cfg_valid : std_logic := '0';
  signal run_k_chunks : std_logic_vector(15 downto 0) := (others => '0');
  signal run_batch : std_logic_vector(3 downto 0) := "0001";
  signal run_precision, run_wait_event, event_reg : std_logic := '0';
  signal tile_done, tile_busy_i : std_logic_vector(NTILE-1 downto 0);
  type tile_acc_t is array (0 to NTILE-1) of signed(31 downto 0);
  signal tile_acc : tile_acc_t := (others => (others => '0'));

  signal dma_w_en, dma_a_en, dma_a_half : std_logic := '0';
  signal dma_addr : std_logic_vector(15 downto 0) := (others => '0');
  signal dma_data : std_logic_vector(63 downto 0) := (others => '0');
  signal dma_mask : std_logic_vector(7 downto 0) := (others => '0');

  signal red_sum, red_max : signed(31 downto 0);
  signal mesh_out_valid_r : std_logic := '0';
  signal mesh_out_data_r : std_logic_vector(31 downto 0) := (others => '0');
  signal mesh_in_ready_i : std_logic;

  type state_t is (S_IDLE, S_DMA_REQ, S_DMA_WAIT, S_RUN_CFG,
                   S_RUN_START, S_RUN_WAIT, S_FINISH);
  signal state : state_t := S_IDLE;
  signal op_r, mask_r, event_r, flags_r : std_logic_vector(7 downto 0) := (others => '0');
  signal len_r, beat : unsigned(15 downto 0) := (others => '0');
  signal dst_r : std_logic_vector(31 downto 0) := (others => '0');
  signal src_r : std_logic_vector(63 downto 0) := (others => '0');
  signal run_mask, done_seen : std_logic_vector(NTILE-1 downto 0) := (others => '0');
  signal effective_mask : std_logic_vector(7 downto 0);

  signal desc_done_r, barrier_done_r : std_logic := '0';
  signal desc_event_r, active_expert_r : std_logic_vector(7 downto 0) := (others => '0');
  signal mem_req_valid_r : std_logic := '0';
  signal mem_req_addr_r : std_logic_vector(63 downto 0) := (others => '0');
  signal barrier_epoch_r : unsigned(15 downto 0) := (others => '0');
  signal reduce_result_r : signed(31 downto 0) := (others => '0');
  signal mode_prefill_r, mode_ws_r : std_logic := '0';
  signal kv_base_r : std_logic_vector(63 downto 0) := (others => '0');
begin
  d_op <= desc(7 downto 0);
  d_mask <= desc(15 downto 8);
  d_len <= desc(31 downto 16);
  d_dst <= desc(63 downto 32);
  d_src <= desc(127 downto 64);
  d_event <= desc(167 downto 160);
  d_expert <= desc(175 downto 168);
  d_batch <= desc(183 downto 176);
  d_flags <= desc(191 downto 184);
  d_aux <= desc(255 downto 192);

  desc_ready <= '1' when state = S_IDLE else '0';
  desc_done <= desc_done_r;
  desc_event <= desc_event_r;
  mem_req_valid <= mem_req_valid_r;
  mem_req_addr <= mem_req_addr_r;
  tile_busy <= tile_busy_i;
  barrier_epoch <= std_logic_vector(barrier_epoch_r);
  barrier_done <= barrier_done_r;
  reduce_result <= reduce_result_r;
  process(tile_acc, acc_tile_sel)
  begin
    if is_x(acc_tile_sel) then
      acc_out <= (others => '0');
    else
      acc_out <= tile_acc(to_integer(unsigned(acc_tile_sel)) mod NTILE);
    end if;
  end process;
  mesh_in_ready <= mesh_in_ready_i;
  mesh_out_valid <= mesh_out_valid_r;
  mesh_out_data <= mesh_out_data_r;
  mode_prefill <= mode_prefill_r;
  mode_weight_stationary <= mode_ws_r;
  kv_base <= kv_base_r;
  active_expert <= active_expert_r;

  process(d_mask, d_expert, expert_mask, expert_valid)
  begin
    if is_x(d_expert) then
      effective_mask <= d_mask;
    elsif d_expert /= x"00" and
          expert_valid(to_integer(unsigned(d_expert(3 downto 0)))) = '1' then
      effective_mask <= d_mask and
        expert_mask(to_integer(unsigned(d_expert(3 downto 0))));
    else
      effective_mask <= d_mask;
    end if;
  end process;

  gen_tiles : for g in 0 to NTILE-1 generate
    signal w_en, a_en : std_logic;
  begin
    w_en <= dma_w_en and dma_mask(g);
    a_en <= dma_a_en and dma_mask(g);
    tile_i : entity work.piranha_tile
      generic map (LANES => LANES, WDEPTH => WDEPTH, ADEPTH => ADEPTH)
      port map (
        clk => clk, rst => rst,
        disable_tile => defect_mask_in(g),
        cfg_valid => tile_cfg_valid,
        cfg_w_base => dst_r(15 downto 0),
        cfg_a_base => src_r(15 downto 0),
        cfg_k_chunks => run_k_chunks,
        cfg_batch => run_batch,
        cfg_precision => run_precision,
        cfg_scale_shift => "00000",
        cfg_wait_event => run_wait_event,
        event_in => event_reg,
        start => tile_start(g),
        busy => tile_busy_i(g),
        done => tile_done(g),
        acc_sel => acc_batch_sel,
        acc_out => tile_acc(g),
        w_wr_en => w_en,
        w_wr_addr => dma_addr,
        w_wr_data => dma_data,
        a_wr_en => a_en,
        a_wr_addr => dma_addr,
        a_wr_half => dma_a_half,
        a_wr_data => dma_data
      );
  end generate;

  process(tile_acc, defect_mask_in)
    variable s, m : signed(31 downto 0);
  begin
    s := (others => '0');
    m := x"80000000";
    for ri in 0 to NTILE-1 loop
      if defect_mask_in(ri) = '0' then
        s := s + tile_acc(ri);
        if tile_acc(ri) > m then
          m := tile_acc(ri);
        end if;
      end if;
    end loop;
    red_sum <= s;
    red_max <= m;
  end process;

  mesh_in_ready_i <= (not mesh_out_valid_r) or mesh_out_ready;
  process(clk)
  begin
    if rising_edge(clk) then
      if rst = '1' then
        mesh_out_valid_r <= '0';
        mesh_out_data_r <= (others => '0');
      elsif mesh_in_valid = '1' and mesh_in_ready_i = '1' then
        mesh_out_valid_r <= '1';
        mesh_out_data_r <= mesh_in_data;
      elsif mesh_out_ready = '1' then
        mesh_out_valid_r <= '0';
      end if;
    end if;
  end process;

  process(clk)
  begin
    if rising_edge(clk) then
      if rst = '1' then
        state <= S_IDLE; desc_done_r <= '0'; desc_event_r <= (others => '0');
        mem_req_valid_r <= '0'; mem_req_addr_r <= (others => '0');
        tile_start <= (others => '0'); tile_cfg_valid <= '0';
        dma_w_en <= '0'; dma_a_en <= '0'; dma_a_half <= '0';
        dma_addr <= (others => '0'); dma_data <= (others => '0');
        dma_mask <= (others => '0');
        barrier_epoch_r <= (others => '0'); barrier_done_r <= '0';
        reduce_result_r <= (others => '0'); event_reg <= '0';
        mode_prefill_r <= '0'; mode_ws_r <= '0';
        kv_base_r <= (others => '0'); active_expert_r <= (others => '0');
        op_r <= (others => '0'); mask_r <= (others => '0');
        event_r <= (others => '0'); flags_r <= (others => '0');
        len_r <= (others => '0'); beat <= (others => '0');
        dst_r <= (others => '0'); src_r <= (others => '0');
        run_mask <= (others => '0'); done_seen <= (others => '0');
        run_k_chunks <= (others => '0'); run_batch <= "0001";
        run_precision <= '0'; run_wait_event <= '0';
      else
        desc_done_r <= '0';
        barrier_done_r <= '0';
        tile_start <= (others => '0');
        tile_cfg_valid <= '0';
        dma_w_en <= '0';
        dma_a_en <= '0';
        case state is
          when S_IDLE =>
            if desc_valid = '1' then
              op_r <= d_op; event_r <= d_event; flags_r <= d_flags;
              mask_r <= effective_mask;
              len_r <= unsigned(d_len); dst_r <= d_dst; src_r <= d_src;
              beat <= (others => '0');
              active_expert_r <= d_expert;
              mode_ws_r <= d_flags(0);
              mode_prefill_r <= d_flags(1);
              if d_op = OP_DMA_W or d_op = OP_DMA_A then
                state <= S_DMA_REQ;
              elsif d_op = OP_RUN then
                run_k_chunks <= d_len;
                run_batch <= d_batch(3 downto 0);
                run_precision <= d_flags(3);
                run_wait_event <= d_flags(2);
                run_mask <= effective_mask(NTILE-1 downto 0) and
                            (not defect_mask_in);
                done_seen <= (others => '0');
                state <= S_RUN_CFG;
              elsif d_op = OP_BARRIER then
                barrier_epoch_r <= barrier_epoch_r + 1;
                barrier_done_r <= '1';
                state <= S_FINISH;
              elsif d_op = OP_REDUCE then
                if d_flags(4) = '1' then
                  reduce_result_r <= red_max;
                else
                  reduce_result_r <= red_sum;
                end if;
                state <= S_FINISH;
              elsif d_op = OP_CFG then
                case d_aux(7 downto 0) is
                  when x"01" => kv_base_r <= d_src;
                  when x"02" =>
                    expert_mask(to_integer(unsigned(d_expert(3 downto 0)))) <= d_mask;
                    expert_valid(to_integer(unsigned(d_expert(3 downto 0)))) <= '1';
                  when x"03" => event_reg <= '1';
                  when x"04" => event_reg <= '0';
                  when others => null;
                end case;
                state <= S_FINISH;
              else
                state <= S_FINISH;
              end if;
            end if;
          when S_DMA_REQ =>
            if beat >= len_r then
              state <= S_FINISH;
            else
              mem_req_valid_r <= '1';
              mem_req_addr_r <= std_logic_vector(
                unsigned(src_r) + shift_left(resize(beat, 64), 3));
              if mem_req_ready = '1' then
                state <= S_DMA_WAIT;
              end if;
            end if;
          when S_DMA_WAIT =>
            mem_req_valid_r <= '0';
            if mem_rsp_valid = '1' then
              dma_data <= mem_rsp_data;
              dma_mask <= mask_r;
              if op_r = OP_DMA_W then
                dma_w_en <= '1';
                dma_addr <= std_logic_vector(unsigned(dst_r(15 downto 0)) + beat);
              else
                dma_a_en <= '1';
                dma_a_half <= beat(0);
                dma_addr <= std_logic_vector(unsigned(dst_r(15 downto 0)) +
                                             shift_right(beat, 1));
              end if;
              beat <= beat + 1;
              state <= S_DMA_REQ;
            end if;
          when S_RUN_CFG =>
            tile_cfg_valid <= '1';
            state <= S_RUN_START;
          when S_RUN_START =>
            tile_start <= mask_r(NTILE-1 downto 0);
            state <= S_RUN_WAIT;
          when S_RUN_WAIT =>
            done_seen <= done_seen or tile_done;
            if ((done_seen or tile_done) and run_mask) = run_mask then
              barrier_epoch_r <= barrier_epoch_r + 1;
              barrier_done_r <= '1';
              state <= S_FINISH;
            end if;
          when S_FINISH =>
            desc_done_r <= '1';
            desc_event_r <= event_r;
            state <= S_IDLE;
        end case;
      end if;
    end if;
  end process;
end architecture;
