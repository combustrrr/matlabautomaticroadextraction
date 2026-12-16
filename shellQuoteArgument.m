function quoted = shellQuoteArgument(value)
% Quote one argument for Octave system(), never a whole command.
% POSIX single quotes prevent $, backtick and command-substitution expansion.
    if ~ischar(value) || any(value == char(0)) || any(value == char(10)) || any(value == char(13))
        error('Unsafe process argument');
    end
    if ispc()
        % cmd.exe expansion has additional rules; reject metacharacters rather
        % than pretending that double quotes neutralize percent/bang expansion.
        if any(ismember(value, '%!"&|<>^()'))
            error('Unsupported Windows shell metacharacter in path');
        end
        quoted = [char(34) value char(34)];
    else
        q = char(39);
        quoted = [q strrep(value, q, [q char(34) q char(34) q]) q];
    end
end
