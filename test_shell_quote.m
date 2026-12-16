% Run: octave --quiet test_shell_quote.m
q = char(39);
if ispc()
    rejected = false;
    try
        shellQuoteArgument('image%PATH%.png');
    catch
        rejected = true;
    end
    assert(rejected);
else
    values = {'ordinary.png', 'image $(printf INJECTED).png', ...
        ['image' q 'with quote.png'], 'image`printf INJECTED`.png'};
    for i = 1:numel(values)
        [status, result] = system(['printf %s ' shellQuoteArgument(values{i})]);
        assert(status == 0);
        assert(strcmp(result, values{i}));
    end
end
disp('Shell argument quoting checks passed');
